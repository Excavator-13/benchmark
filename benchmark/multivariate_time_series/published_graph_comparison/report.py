"""Four-window reporting, paired benefit arithmetic and saved recomputation.

Every method and simple baseline is scored on the same four windows 24..27, the
same original-unit labels and the same node masks (activity groups and the true
published graph's coverage).  The main result uses the **a** predictions and the
validated common alpha; the prespecified sensitivity alpha and the b repetitions
are reported alongside without changing any frozen decision.

The paired benefit follows P02 section 5: for each model seed the three shuffled
controls are averaged first, and the published graph must beat both the self
branch and that shuffled average with at least two positive seeds and a median
benefit of at least 1%.  The full-grid RMSE may worsen by at most 1% relative to
the frozen LastValue reference.  Zero and negative benefits are valid results.
"""

from __future__ import annotations

import math
import statistics
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from benchmark.nograph_baseline import metrics as p01_metrics
from benchmark.nograph_baseline import protocol as p01

from . import protocol
from .selection import normalized_mae_difference

__all__ = [
    "METHOD_KEYS",
    "last_value",
    "score_method",
    "alpha_benefit",
    "build_report",
    "report_digest",
    "recompute_report",
    "group_claim_scope",
]

BASELINE_KEYS: Tuple[str, ...] = ("LastValue", "SharedRidge")

#: Prediction keys carry method/alpha/seed/optional graph seed.
METHOD_KEYS: Tuple[str, ...] = (
    "self",
    "published",
    "shuffled",
)


def predict_key(
    method: str,
    alpha: float,
    model_seed: int,
    graph_seed: Optional[int] = None,
) -> str:
    suffix = f"-g{int(graph_seed)}" if graph_seed is not None else ""
    return f"{method}-a{float(alpha):g}-s{int(model_seed)}{suffix}"


def last_value(test_inputs: np.ndarray) -> np.ndarray:
    values = np.asarray(test_inputs, dtype=np.float64)
    if values.ndim != 3 or values.shape[2] != p01.INPUT_LENGTH:
        raise protocol.ProtocolError("test inputs must be [windows, nodes, 6]")
    return np.repeat(values[:, :, -1:], p01.HORIZON, axis=2)


def _aligned(prediction: np.ndarray, labels: np.ndarray) -> np.ndarray:
    array = np.ascontiguousarray(prediction, dtype=np.float64)
    if array.shape != labels.shape:
        raise protocol.ProtocolError(
            f"prediction shape {array.shape} differs from the common label grid "
            f"{labels.shape}"
        )
    if not np.isfinite(array).all():
        raise protocol.ProtocolError("prediction contains nonfinite values")
    return array


def score_method(
    prediction: np.ndarray,
    labels: np.ndarray,
    *,
    masks: Mapping[str, np.ndarray],
) -> Dict[str, Any]:
    array = _aligned(prediction, labels)
    overall = p01_metrics.error_metrics(array, labels)
    windows = {
        f"start_{int(start)}": p01_metrics.error_metrics(array[index], labels[index])
        for index, start in enumerate(protocol.TEST_STARTS)
    }
    horizons = p01_metrics.horizon_metrics(array, labels)
    groups = p01_metrics.masked_group_metrics(
        array,
        labels,
        masks,
        global_absolute=float(overall["absolute_error_sum"]),
        global_squared=float(overall["squared_error_sum"]),
    )
    clipped = np.clip(array, 0.0, None)
    clipped_metrics = p01_metrics.error_metrics(clipped, labels)
    return {
        "overall": overall,
        "windows": windows,
        "horizons": horizons,
        "groups": groups,
        "negative_prediction_ratio": float((array < 0).mean()),
        "clipping_sensitivity": {
            "definition": "predictions clipped to >= 0 after fitting; diagnostic only",
            "MAE": float(clipped_metrics["MAE"]),
            "MSE": float(clipped_metrics["MSE"]),
            "RMSE": float(clipped_metrics["RMSE"]),
            "MAE_change": float(clipped_metrics["MAE"] - overall["MAE"]),
            "MSE_change": float(clipped_metrics["MSE"] - overall["MSE"]),
        },
    }


def _group_masks(
    coverage: np.ndarray, activity_masks: Mapping[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """Keep boolean group masks; continuous activity fractions are not groups."""
    masks = {
        name: np.asarray(mask, dtype=bool)
        for name, mask in sorted(activity_masks.items())
        if np.asarray(mask).dtype == np.bool_
    }
    masks.update(p01_metrics.neighbor_group_masks(coverage))
    return masks


def _median(values: Sequence[float]) -> Optional[float]:
    numbers = [float(value) for value in values if value is not None]
    if not numbers:
        return None
    return float(statistics.median(numbers))


def alpha_benefit(
    predictions: Mapping[str, np.ndarray],
    labels: np.ndarray,
    *,
    alpha: float,
    masks: Mapping[str, np.ndarray],
) -> Dict[str, Any]:
    """Compute the seeded paired benefit for one alpha from a predictions."""
    overall: Dict[str, Any] = {}
    for seed in protocol.MODEL_SEEDS:
        real_key = predict_key(protocol.METHOD_PUBLISHED, alpha, seed)
        self_key = predict_key(protocol.METHOD_SELF, 0.0, seed)
        for key in (real_key, self_key):
            if key not in predictions:
                raise protocol.ProtocolError(f"report is missing prediction {key}")
        shuffled_keys = [
            predict_key(protocol.METHOD_SHUFFLED, alpha, seed, graph_seed)
            for graph_seed in protocol.SHUFFLE_SEEDS
        ]
        for key in shuffled_keys:
            if key not in predictions:
                raise protocol.ProtocolError(f"report is missing prediction {key}")
        real = p01_metrics.error_metrics(_aligned(predictions[real_key], labels), labels)
        self_scores = p01_metrics.error_metrics(
            _aligned(predictions[self_key], labels), labels
        )
        shuffled_maes = [
            float(
                p01_metrics.error_metrics(_aligned(predictions[key], labels), labels)["MAE"]
            )
            for key in shuffled_keys
        ]
        shuffled_mean = float(np.mean(shuffled_maes))
        self_mae = float(self_scores["MAE"])
        real_mae = float(real["MAE"])
        overall[str(seed)] = {
            "published_MAE": real_mae,
            "self_MAE": self_mae,
            "shuffled_MAE_per_graph": shuffled_maes,
            "shuffled_MAE_mean": shuffled_mean,
            "shuffled_comparator_rule": "arithmetic mean of the three graph seeds",
            "benefit_vs_self": (self_mae - real_mae) / self_mae if self_mae > 0 else None,
            "benefit_vs_shuffled": (
                (shuffled_mean - real_mae) / shuffled_mean if shuffled_mean > 0 else None
            ),
            "published_RMSE": float(real["RMSE"]),
        }
    benefits_self = [overall[str(seed)]["benefit_vs_self"] for seed in protocol.MODEL_SEEDS]
    benefits_shuffled = [
        overall[str(seed)]["benefit_vs_shuffled"] for seed in protocol.MODEL_SEEDS
    ]
    groups: Dict[str, Any] = {}
    group_pass: List[str] = []
    for name, mask in masks.items():
        node_mask = np.asarray(mask, dtype=bool)
        if not node_mask.any():
            groups[name] = {"status": "empty"}
            continue
        per_seed: Dict[str, Any] = {}
        for seed in protocol.MODEL_SEEDS:
            real_key = predict_key(protocol.METHOD_PUBLISHED, alpha, seed)
            self_key = predict_key(protocol.METHOD_SELF, 0.0, seed)
            real = p01_metrics.error_metrics(
                _aligned(predictions[real_key][:, node_mask, :], labels[:, node_mask, :]),
                labels[:, node_mask, :],
            )
            self_scores = p01_metrics.error_metrics(
                _aligned(predictions[self_key][:, node_mask, :], labels[:, node_mask, :]),
                labels[:, node_mask, :],
            )
            shuffled = [
                p01_metrics.error_metrics(
                    _aligned(
                        predictions[predict_key(protocol.METHOD_SHUFFLED, alpha, seed, graph_seed)][
                            :, node_mask, :
                        ],
                        labels[:, node_mask, :],
                    ),
                    labels[:, node_mask, :],
                )["MAE"]
                for graph_seed in protocol.SHUFFLE_SEEDS
            ]
            shuffled_mean = float(np.mean(shuffled))
            self_mae = float(self_scores["MAE"])
            real_mae = float(real["MAE"])
            per_seed[str(seed)] = {
                "published_MAE": real_mae,
                "self_MAE": self_mae,
                "shuffled_MAE_mean": shuffled_mean,
                "benefit_vs_self": (
                    (self_mae - real_mae) / self_mae if self_mae > 0 else None
                ),
                "benefit_vs_shuffled": (
                    (shuffled_mean - real_mae) / shuffled_mean
                    if shuffled_mean > 0
                    else None
                ),
            }
        self_values = [per_seed[str(seed)]["benefit_vs_self"] for seed in protocol.MODEL_SEEDS]
        shuffled_values = [
            per_seed[str(seed)]["benefit_vs_shuffled"] for seed in protocol.MODEL_SEEDS
        ]
        passed = _benefit_passes(self_values) and _benefit_passes(shuffled_values)
        if passed:
            group_pass.append(name)
        groups[name] = {
            "status": "ok",
            "nodes": int(node_mask.sum()),
            "elements": int(node_mask.sum() * p01.HORIZON * len(protocol.TEST_STARTS)),
            "per_seed": per_seed,
            "median_benefit_vs_self": _median(self_values),
            "median_benefit_vs_shuffled": _median(shuffled_values),
            "passes_benefit_rule": bool(passed),
        }
    lastvalue = p01_metrics.error_metrics(
        _aligned(predictions["LastValue"], labels), labels
    )
    real_rmse_mean = float(
        np.mean([overall[str(seed)]["published_RMSE"] for seed in protocol.MODEL_SEEDS])
    )
    lastvalue_rmse = float(lastvalue["RMSE"])
    degradation = (
        (real_rmse_mean - lastvalue_rmse) / lastvalue_rmse if lastvalue_rmse > 0 else None
    )
    self_pass = _benefit_passes(benefits_self)
    shuffled_pass = _benefit_passes(benefits_shuffled)
    rmse_pass = bool(degradation is not None and degradation <= protocol.RMSE_DEGRADATION_LIMIT)
    overall_pass = bool(self_pass and shuffled_pass and rmse_pass)
    claim = group_claim_scope(overall_pass, group_pass)
    return {
        "alpha": float(alpha),
        "per_seed": overall,
        "median_benefit_vs_self": _median(benefits_self),
        "median_benefit_vs_shuffled": _median(benefits_shuffled),
        "positive_seeds_vs_self": sum(1 for value in benefits_self if value is not None and value > 0),
        "positive_seeds_vs_shuffled": sum(
            1 for value in benefits_shuffled if value is not None and value > 0
        ),
        "required_positive_seeds": protocol.BENEFIT_MIN_SEED_FRACTION[0],
        "required_median_benefit": protocol.BENEFIT_MIN_MEDIAN,
        "passes_vs_self": bool(self_pass),
        "passes_vs_shuffled": bool(shuffled_pass),
        "rmse_constraint": {
            "published_RMSE_seed_mean": real_rmse_mean,
            "LastValue_RMSE": lastvalue_rmse,
            "relative_degradation": degradation,
            "limit": protocol.RMSE_DEGRADATION_LIMIT,
            "passes": bool(rmse_pass),
        },
        "groups": groups,
        "qualified_groups": group_pass,
        "overall_improvement": overall_pass,
        "claim_scope": claim,
    }


def _benefit_passes(values: Sequence[Optional[float]]) -> bool:
    numbers = [float(value) for value in values if value is not None]
    if len(numbers) != len(protocol.MODEL_SEEDS):
        return False
    positive = sum(1 for value in numbers if value > 0)
    median = statistics.median(numbers)
    return bool(
        positive >= protocol.BENEFIT_MIN_SEED_FRACTION[0]
        and median >= protocol.BENEFIT_MIN_MEDIAN
    )


def group_claim_scope(overall_pass: bool, groups: Sequence[str]) -> str:
    if overall_pass:
        return "overall"
    if groups:
        return "groups:" + ",".join(groups)
    return "none"


def test_repetition(
    dataset: str,
    device: str,
    labels: np.ndarray,
    predictions: Mapping[str, np.ndarray],
    admission: Mapping[str, Any],
) -> Dict[str, Any]:
    tolerance = (
        protocol.CPU_REPEAT_TOLERANCE
        if device == "cpu"
        else protocol.CUDA_REPEAT_TOLERANCE
    )
    entries: Dict[str, Any] = {}
    problems: List[str] = []
    for condition in protocol.condition_matrix(dataset):
        if condition.repeat != "a":
            continue
        key = predict_key(condition.method, condition.alpha, condition.model_seed, condition.graph_seed)
        try:
            prediction_a = _aligned(predictions[key], labels)
            prediction_b = _aligned(predictions[f"repeat-b-{key}"], labels)
        except (KeyError, protocol.ProtocolError) as exc:
            problems.append(f"{condition.slug()}: {exc}")
            continue
        mae_a = float(p01_metrics.error_metrics(prediction_a, labels)["MAE"])
        mae_b = float(p01_metrics.error_metrics(prediction_b, labels)["MAE"])
        difference = normalized_mae_difference(mae_a, mae_b)
        max_abs = float(np.max(np.abs(prediction_a - prediction_b)))
        passed = bool(difference <= tolerance)
        if not passed:
            problems.append(
                f"{condition.slug()}: test a/b normalized MAE difference {difference:g} "
                f"exceeds {tolerance:g}"
            )
        entries[condition.slug()] = {
            "MAE_a": mae_a,
            "MAE_b": mae_b,
            "normalized_difference": difference,
            "max_absolute_prediction_difference": max_abs,
            "tolerance": tolerance,
            "status": "pass" if passed else "fail",
        }
    return {
        "rule": "same P01 6.2 tolerance applied after the frozen selection",
        "tolerance": tolerance,
        "entries": entries,
        "status": "pass" if not problems else "fail",
        "problems": problems,
        "selection_unchanged": True,
        "admission_id": admission.get("admission_id"),
    }


def build_report(
    *,
    dataset: str,
    node_keys: np.ndarray,
    test_inputs: np.ndarray,
    test_targets: np.ndarray,
    predictions: Mapping[str, np.ndarray],
    selection: Mapping[str, Any],
    admission: Mapping[str, Any],
    coverage: np.ndarray,
    activity_masks: Mapping[str, np.ndarray],
    evidence_identity: Mapping[str, Any],
    created_at: str,
) -> Dict[str, Any]:
    """Score the common four-window grid and apply the P02 section 5 rules."""
    protocol.validate_dataset(dataset)
    labels = np.ascontiguousarray(test_targets, dtype=np.float64)
    inputs = np.asarray(test_inputs, dtype=np.float64)
    keys = np.asarray(node_keys, dtype=np.int64)
    if labels.shape[:2] != (len(protocol.TEST_STARTS), keys.shape[0]):
        raise protocol.ProtocolError(
            f"test grid {labels.shape} does not cover {len(protocol.TEST_STARTS)} "
            f"windows and {keys.shape[0]} canonical nodes"
        )
    if "LastValue" not in predictions:
        predictions = dict(predictions)
        predictions["LastValue"] = last_value(inputs)
    masks = _group_masks(np.asarray(coverage, dtype=np.bool_), activity_masks)
    expected_keys = [predict_key(protocol.METHOD_SELF, 0.0, seed) for seed in protocol.MODEL_SEEDS]
    for seed in protocol.MODEL_SEEDS:
        for alpha in protocol.FUSION_ALPHAS:
            expected_keys.append(predict_key(protocol.METHOD_PUBLISHED, alpha, seed))
            for graph_seed in protocol.SHUFFLE_SEEDS:
                expected_keys.append(
                    predict_key(protocol.METHOD_SHUFFLED, alpha, seed, graph_seed)
                )
    missing = [key for key in expected_keys if key not in predictions]
    if missing:
        raise protocol.ProtocolError(f"report is missing required predictions: {missing}")
    methods: Dict[str, Any] = {}
    total_elements = int(labels.size)
    total_nodes = int(keys.shape[0])
    for key in expected_keys + list(BASELINE_KEYS):
        if key not in predictions:
            raise protocol.ProtocolError(f"report is missing prediction {key}")
        methods[key] = score_method(predictions[key], labels, masks=masks)
        for name, group in methods[key]["groups"].items():
            elements = int(group.get("elements") or 0)
            nodes = int(group.get("nodes") or 0)
            group["element_share"] = (
                float(elements) / float(total_elements) if total_elements else None
            )
            group["node_share"] = float(nodes) / float(total_nodes) if total_nodes else None
    for key in methods:
        for name, group in methods[key]["groups"].items():
            reference = methods["LastValue"]["groups"].get(name, {})
            if group.get("MAE") is not None and reference.get("MAE") is not None:
                group["MAE_minus_LastValue"] = float(group["MAE"] - reference["MAE"])
                group["MSE_minus_LastValue"] = float(group["MSE"] - reference["MSE"])
    selected_alpha = float(selection["selected_alpha"])
    sensitivity_alpha = float(selection["sensitivity_alpha"])
    benefit = alpha_benefit(predictions, labels, alpha=selected_alpha, masks=masks)
    sensitivity = alpha_benefit(
        predictions, labels, alpha=sensitivity_alpha, masks=masks
    )
    baselines = {
        key: {
            "overall": methods[key]["overall"],
            "negative_prediction_ratio": methods[key]["negative_prediction_ratio"],
        }
        for key in BASELINE_KEYS
    }
    reference_differences = {}
    for key in expected_keys:
        record = methods[key]["overall"]
        reference_differences[key] = {
            "MAE_minus_LastValue": float(record["MAE"] - methods["LastValue"]["overall"]["MAE"]),
            "MSE_minus_LastValue": float(record["MSE"] - methods["LastValue"]["overall"]["MSE"]),
            "MAE_minus_SharedRidge": float(
                record["MAE"] - methods["SharedRidge"]["overall"]["MAE"]
            ),
            "MSE_minus_SharedRidge": float(
                record["MSE"] - methods["SharedRidge"]["overall"]["MSE"]
            ),
        }
    report = {
        "kind": "t007-report",
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "dataset": dataset,
        "created_at": created_at,
        "admission": {
            "admission_id": admission.get("admission_id"),
            "evidence_sha256": admission.get("evidence_sha256"),
            "selected_alpha": selected_alpha,
            "sensitivity_alpha": sensitivity_alpha,
            "test_observations_used": admission.get("test_observations_used"),
        },
        "grid": {
            "windows": list(protocol.TEST_STARTS),
            "input_length": p01.INPUT_LENGTH,
            "horizon": p01.HORIZON,
            "nodes": int(keys.shape[0]),
            "elements": int(labels.size),
            "node_keys_sha256": _array_sha256(keys),
            "labels_sha256": _array_sha256(labels),
            "coverage_sha256": _array_sha256(np.asarray(coverage, dtype=np.uint8)),
            "coverage_definition_id": protocol.COVERAGE_DEFINITION_ID,
            "covered_nodes": int(np.asarray(coverage, dtype=bool).sum()),
            "activity_groups": sorted(
                name for name in masks if name.startswith("activity_")
            ),
            "same_labels_and_masks_for_every_method": True,
        },
        "selection": dict(selection),
        "methods": methods,
        "baselines": baselines,
        "reference_differences": reference_differences,
        "benefit": benefit,
        "sensitivity": sensitivity,
        "claim": {
            "scope": benefit["claim_scope"],
            "overall_improvement": benefit["overall_improvement"],
            "qualified_groups": benefit["qualified_groups"],
            "rule": (
                "at least 2/3 seeds positive and median paired MAE benefit >= 1% "
                "against both the self branch and the three-graph shuffled mean, "
                "with full-grid RMSE degradation <= 1% versus LastValue"
            ),
            "zero_or_negative_benefit_is_a_valid_result": True,
        },
        "graph_cutoff": {
            "construction_cutoff_unknown": True,
            "note": (
                "the published graph construction cutoff is unknown; interpretation "
                "is limited to this fixed evaluation period"
            ),
        },
        "evidence": {
            "identity": dict(evidence_identity),
            "prediction_sha256": {
                key: _array_sha256(value) for key, value in predictions.items()
            },
            "labels_sha256": _array_sha256(labels),
            "keys_sha256": _array_sha256(keys),
            "activity_masks_sha256": {
                name: _array_sha256(np.asarray(mask))
                for name, mask in activity_masks.items()
            },
        },
        "saved_evidence_complete": True,
    }
    device = evidence_identity.get("fit_conditions", {}).get("settings", {}).get("device")
    if device is not None:
        repetition = test_repetition(dataset, device, labels, predictions, admission)
        report["test_repetition"] = repetition
        report["status"] = "pass" if repetition["status"] == "pass" else "test_repetition_failed"
    report["report_id"] = protocol.content_sha256(report)
    return report


def _array_sha256(array: np.ndarray) -> str:
    import hashlib

    value = np.ascontiguousarray(np.asarray(array))
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(str(tuple(value.shape)).encode("ascii"))
    digest.update(b"\0")
    digest.update(value.tobytes(order="C"))
    return digest.hexdigest()


def report_digest(report: Mapping[str, Any]) -> str:
    return protocol.content_sha256(
        {key: value for key, value in report.items() if key != "report_id"}
    )


def recompute_report(
    saved: Mapping[str, Any],
    predictions: Mapping[str, np.ndarray],
    *,
    node_keys: np.ndarray,
    test_inputs: np.ndarray,
    test_targets: np.ndarray,
    selection: Mapping[str, Any],
    coverage: np.ndarray,
    activity_masks: Mapping[str, np.ndarray],
    evidence_identity: Mapping[str, Any],
) -> Dict[str, Any]:
    """Recompute the saved report from saved evidence only."""
    problems: List[str] = []
    if saved.get("kind") != "t007-report":
        problems.append("saved artifact is not a T007 report")
    if saved.get("scientific_version") != protocol.SCIENTIFIC_VERSION:
        problems.append("saved report uses another scientific version")
    if report_digest(saved) != saved.get("report_id"):
        problems.append("saved report was modified after it was produced")
    evidence = saved.get("evidence", {})
    hashes = {
        "keys_sha256": _array_sha256(np.asarray(node_keys, dtype=np.int64)),
        "labels_sha256": _array_sha256(np.asarray(test_targets, dtype=np.float64)),
        "activity_masks_sha256": {
            name: _array_sha256(np.asarray(mask))
            for name, mask in activity_masks.items()
        },
        "prediction_sha256": {
            key: _array_sha256(array) for key, array in predictions.items()
        },
    }
    for name, value in hashes.items():
        if evidence.get(name) != value:
            problems.append(f"saved evidence differs in {name}")
    if saved.get("grid", {}).get("coverage_sha256") != _array_sha256(
        np.asarray(coverage, dtype=np.uint8)
    ):
        problems.append("saved coverage differs from its report hash")
    if problems:
        return {
            "status": "fail", "problems": problems, "differences": {},
            "recomputed_report_id": None, "saved_report_id": saved.get("report_id"),
        }
    rebuilt = build_report(
        dataset=str(saved.get("dataset")),
        node_keys=node_keys,
        test_inputs=test_inputs,
        test_targets=test_targets,
        predictions=predictions,
        selection=selection,
        admission=saved.get("admission", {}),
        coverage=coverage,
        activity_masks=activity_masks,
        evidence_identity=evidence_identity,
        created_at=str(saved.get("created_at", "")),
    )
    differences = {
        section: "differs after recomputation"
        for section, value in rebuilt.items()
        if section != "report_id" and saved.get(section) != value
    }
    problems.extend(f"{section} {reason}" for section, reason in differences.items())
    return {
        "status": "pass" if not problems else "fail",
        "problems": problems,
        "differences": differences,
        "recomputed_report_id": rebuilt.get("report_id"),
        "saved_report_id": saved.get("report_id"),
    }
