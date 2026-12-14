"""Validation-only checkpoint decisions, common alpha and admission freeze.

The shared fusion strength is selected from **a** validation scores only.  For
each eligible alpha and model seed the three shuffled graphs are averaged first,
then averaged with the published graph, and finally the three model seeds are
averaged.  The lowest score wins; an exact tie keeps the smaller alpha.  The
other alpha is retained as the prespecified sensitivity result.

The admission record binds the complete cohort, the selected checkpoints, the
learning/tail evidence and the independent a/b repetition checks.  The explicit
report stage must present an unchanged admission digest before it may decode any
test-period observation.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import protocol

__all__ = [
    "fit_summary",
    "index_records",
    "select_alpha",
    "repetition_checks",
    "build_admission",
    "verify_admission",
    "admission_digest",
    "normalized_mae_difference",
]


def normalized_mae_difference(mae_a: float, mae_b: float) -> float:
    denominator = max(1.0, abs(float(mae_a)), abs(float(mae_b)))
    return abs(float(mae_a) - float(mae_b)) / denominator


def fit_summary(result: Any) -> Dict[str, Any]:
    """Reduce a FitResult to the saved validation evidence used by admission."""
    condition = result.condition
    prediction = np.asarray(result.validation_prediction, dtype=np.float64)
    return {
        "kind": "t007-fit",
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "dataset": condition.dataset,
        "method": condition.method,
        "alpha": float(condition.alpha),
        "model_seed": int(condition.model_seed),
        "graph_seed": condition.graph_seed,
        "repeat": condition.repeat,
        "condition": condition.identity_payload(),
        "condition_id": condition.condition_id(),
        "identity_id": result.identity_id,
        "status": result.status,
        "scale": float(result.scale),
        "updates": int(result.updates),
        "completed_epoch": int(result.completed_epoch),
        "budget_epochs": int(result.budget_epochs),
        "best": {
            "epoch": int(result.best["epoch"]),
            "updates": int(result.best["updates"]),
            "validation_MSE": float(result.best["validation"]["MSE"]),
            "validation_MAE": float(result.best["validation"]["MAE"]),
            "reproduction": result.best.get("reproduction"),
            "selection_metric": result.best.get("selection_metric"),
            "tie_break": result.best.get("tie_break"),
        },
        "validation": {
            "MSE": float(result.validation_metrics["MSE"]),
            "MAE": float(result.validation_metrics["MAE"]),
            "prediction_sha256": _array_sha256(prediction),
            "shape": list(prediction.shape),
        },
        "parameter_report": dict(result.parameter_report),
        "fit_diagnostics": result.fit_diagnostics,
        "history_epochs": len(result.history),
        "warnings": list(result.warnings),
    }


def _array_sha256(array: np.ndarray) -> str:
    value = np.ascontiguousarray(np.asarray(array, dtype="<f8"))
    import hashlib

    digest = hashlib.sha256()
    digest.update(str(tuple(value.shape)).encode("ascii"))
    digest.update(b"\0")
    digest.update(value.tobytes(order="C"))
    return digest.hexdigest()


def index_records(
    records: Iterable[Mapping[str, Any]]
) -> Dict[Tuple[str, float, int, Optional[int], str], Mapping[str, Any]]:
    indexed: Dict[Tuple[str, float, int, Optional[int], str], Mapping[str, Any]] = {}
    for record in records:
        graph_seed = record.get("graph_seed")
        key = (
            str(record["method"]),
            float(record["alpha"]),
            int(record["model_seed"]),
            None if graph_seed is None else int(graph_seed),
            str(record["repeat"]),
        )
        if key in indexed:
            raise protocol.ProtocolError(f"duplicate validation record {key}")
        indexed[key] = record
    return indexed


def _best_mse(record: Mapping[str, Any]) -> float:
    value = record.get("best", {}).get("validation_MSE")
    if value is None:
        value = record.get("validation", {}).get("MSE")
    number = float(value)
    if not math.isfinite(number):
        raise protocol.ProtocolError(
            f"validation MSE is not finite for {record.get('condition_id')}"
        )
    return number


def select_alpha(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Select the common non-zero alpha from the complete a validation cohort."""
    indexed = index_records(records)
    table: Dict[Tuple[float, int], Dict[str, Any]] = {}
    efficiency: List[str] = []
    for alpha in protocol.FUSION_ALPHAS:
        for seed in protocol.MODEL_SEEDS:
            published = indexed.get((protocol.METHOD_PUBLISHED, alpha, seed, None, "a"))
            if published is None:
                raise protocol.ProtocolError(
                    f"validation cohort is missing published alpha={alpha} seed={seed}"
                )
            shuffled_values = []
            for graph_seed in protocol.SHUFFLE_SEEDS:
                record = indexed.get(
                    (protocol.METHOD_SHUFFLED, alpha, seed, graph_seed, "a")
                )
                if record is None:
                    raise protocol.ProtocolError(
                        "validation cohort is missing shuffled "
                        f"alpha={alpha} seed={seed} graph={graph_seed}"
                    )
                shuffled_values.append(_best_mse(record))
            published_value = _best_mse(published)
            shuffled_mean = float(np.mean(shuffled_values))
            combined = (published_value + shuffled_mean) / 2.0
            table[(alpha, seed)] = {
                "published": published_value,
                "shuffled": shuffled_values,
                "shuffled_mean": shuffled_mean,
                "combined": combined,
            }
    scores: List[Dict[str, Any]] = []
    for alpha in protocol.FUSION_ALPHAS:
        seed_scores = [table[(alpha, seed)]["combined"] for seed in protocol.MODEL_SEEDS]
        score = float(np.mean(seed_scores))
        scores.append({"alpha": float(alpha), "score": score, "seed_scores": seed_scores})
    winner = min(scores, key=lambda item: (item["score"], item["alpha"]))
    ties = [item for item in scores if item["score"] == winner["score"]]
    selected = min(item["alpha"] for item in ties)
    if selected != winner["alpha"]:
        winner = next(item for item in scores if item["alpha"] == selected)
    sensitivity = [
        item for item in scores if item["alpha"] != selected
    ]
    if len(sensitivity) != 1:
        raise protocol.ProtocolError("T007 expects exactly one prespecified sensitivity alpha")
    return {
        "rule": (
            "per model seed: mean of the three shuffled validation MSE values, then "
            "an equal-weight mean with the published graph, then an equal-weight "
            "mean over model seeds 0,1,2; lowest score wins and an exact tie keeps "
            "the smaller alpha"
        ),
        "table": {
            f"alpha={alpha}:seed={seed}": table[(alpha, seed)]
            for alpha in protocol.FUSION_ALPHAS
            for seed in protocol.MODEL_SEEDS
        },
        "scores": scores,
        "selected_alpha": float(selected),
        "selected_score": float(winner["score"]),
        "tie": {
            "tied": len(ties) > 1,
            "tie_break": "smaller alpha on an exact score tie",
            "candidates": [item["alpha"] for item in ties],
        },
        "sensitivity_alpha": float(sensitivity[0]["alpha"]),
        "sensitivity_score": float(sensitivity[0]["score"]),
        "b_used": False,
        "efficiency_notes": efficiency,
    }


def repetition_checks(
    records_a: Mapping[Tuple[str, float, int, Optional[int], str], Mapping[str, Any]],
    records_b: Mapping[Tuple[str, float, int, Optional[int], str], Mapping[str, Any]],
    predictions_a: Mapping[str, np.ndarray],
    predictions_b: Mapping[str, np.ndarray],
    *,
    device: str,
) -> Dict[str, Any]:
    """Compare each a/b validation pair under the P01 6.2 tolerance."""
    tolerance = (
        protocol.CPU_REPEAT_TOLERANCE if device == "cpu" else protocol.CUDA_REPEAT_TOLERANCE
    )
    entries: Dict[str, Any] = {}
    problems: List[str] = []
    for key, record_a in records_a.items():
        if record_a.get("repeat") != "a":
            continue
        key_b = (key[0], key[1], key[2], key[3], "b")
        record_b = records_b.get(key_b)
        if record_b is None:
            problems.append(f"missing b repetition for {key}")
            continue
        slug = _slug(record_a)
        mae_a = float(record_a["validation"]["MAE"])
        mae_b = float(record_b["validation"]["MAE"])
        difference = normalized_mae_difference(mae_a, mae_b)
        prediction_a = predictions_a.get(slug)
        prediction_b = predictions_b.get(slug)
        max_abs = None
        if prediction_a is not None and prediction_b is not None:
            if prediction_a.shape != prediction_b.shape:
                problems.append(f"a/b validation prediction shapes differ for {slug}")
            else:
                max_abs = float(np.max(np.abs(prediction_a - prediction_b)))
        else:
            problems.append(f"missing a/b validation predictions for {slug}")
        passed = bool(difference <= tolerance and (max_abs is None or math.isfinite(max_abs)))
        if not passed:
            problems.append(
                f"{slug}: normalized validation MAE difference {difference:g} "
                f"exceeds {tolerance:g}"
            )
        entries[slug] = {
            "a_MAE": mae_a,
            "b_MAE": mae_b,
            "normalized_difference": difference,
            "max_absolute_prediction_difference": max_abs,
            "tolerance": tolerance,
            "status": "pass" if passed else "fail",
        }
    return {
        "device": device,
        "tolerance": tolerance,
        "rule": "abs(MAE_a-MAE_b)/max(1,MAE_a,MAE_b)",
        "entries": entries,
        "status": "pass" if not problems else "fail",
        "problems": problems,
    }


def _slug(record: Mapping[str, Any]) -> str:
    graph = record.get("graph_seed")
    suffix = f"-g{int(graph)}" if graph is not None else ""
    return (
        f"{record['dataset']}-{record['method']}{suffix}-a{float(record['alpha']):g}"
        f"-s{int(record['model_seed'])}-{record['repeat']}"
    )


def cohort_problems(
    records_a: Mapping[Tuple[str, float, int, Optional[int], str], Mapping[str, Any]],
    dataset: str,
) -> List[str]:
    expected = protocol.condition_matrix(dataset)
    problems: List[str] = []
    for condition in expected:
        if condition.repeat != "a":
            continue
        key = (
            condition.method,
            float(condition.alpha),
            int(condition.model_seed),
            condition.graph_seed,
            "a",
        )
        if key not in records_a:
            problems.append(f"missing a trajectory {condition.slug()}")
    return problems


def admission_digest(
    dataset: str,
    records: Sequence[Mapping[str, Any]],
    prediction_hashes: Mapping[str, str],
    selection: Mapping[str, Any],
    repetition: Mapping[str, Any],
) -> str:
    ordered = sorted(records, key=lambda item: _slug(item))
    payload = {
        "kind": "t007-validation-evidence",
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "dataset": dataset,
        "records": list(ordered),
        "prediction_hashes": {key: prediction_hashes[key] for key in sorted(prediction_hashes)},
        "selection": selection,
        "repetition": repetition,
    }
    return protocol.content_sha256(payload)


def build_admission(
    *,
    dataset: str,
    records: Sequence[Mapping[str, Any]],
    records_b: Sequence[Mapping[str, Any]],
    predictions_a: Mapping[str, np.ndarray],
    predictions_b: Mapping[str, np.ndarray],
    device: str,
    created_at: str,
) -> Dict[str, Any]:
    """Freeze the complete validation decision before any test access."""
    protocol.validate_dataset(dataset)
    indexed_a = index_records(records)
    indexed_b = index_records(records_b)
    problems: List[str] = []
    problems.extend(cohort_problems(indexed_a, dataset))
    for record in records:
        if record.get("dataset") != dataset:
            problems.append("a validation record belongs to another dataset")
        if record.get("scientific_version") != protocol.SCIENTIFIC_VERSION:
            problems.append("a validation record uses another scientific version")
        if record.get("status") != "completed":
            problems.append(f"{_slug(record)} did not complete its fixed budget")
        if int(record.get("history_epochs", 0)) != int(record.get("budget_epochs", -1)):
            problems.append(f"{_slug(record)} has an incomplete training history")
    for record in records_b:
        if record.get("status") != "completed":
            problems.append(f"{_slug(record)} did not complete its fixed budget")
        if int(record.get("history_epochs", 0)) != int(record.get("budget_epochs", -1)):
            problems.append(f"{_slug(record)} has an incomplete training history")
    repetition = repetition_checks(
        indexed_a, indexed_b, predictions_a, predictions_b, device=device
    )
    if repetition["status"] != "pass":
        problems.extend(repetition["problems"])
    selection = select_alpha(records)

    self_records = [
        record for record in records if record["method"] == protocol.METHOD_SELF
    ]
    self_learning_passes = sum(
        1
        for record in self_records
        if bool(record.get("fit_diagnostics", {}).get("fit_learning_passes"))
    )
    self_tail_passes = sum(
        1
        for record in self_records
        if bool(
            record.get("fit_diagnostics", {})
            .get("checks", {})
            .get("tail_improvement_at_most_1pct")
        )
    )
    learning_ok = self_learning_passes >= 2 and self_tail_passes >= 2
    if not learning_ok:
        problems.append(
            "the fresh self branch does not clear the T006 learning/tail gates "
            f"(learning {self_learning_passes}/3, tail {self_tail_passes}/3)"
        )
    graph_anomalies = [
        _slug(record)
        for record in records
        if record["method"] != protocol.METHOD_SELF
        and bool(record.get("fit_diagnostics", {}).get("graph_anomaly", {}).get("flagged"))
    ]
    prediction_hashes = {
        _slug(record): str(record["validation"]["prediction_sha256"])
        for record in records
    }
    for record_b in records_b:
        prediction_hashes[_slug(record_b)] = str(record_b["validation"]["prediction_sha256"])
    digest = admission_digest(
        dataset, records + records_b, prediction_hashes, selection, repetition
    )
    admission = {
        "kind": "t007-validation-admission",
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "dataset": dataset,
        "created_at": created_at,
        "cohort": {
            "expected_a": 27,
            "observed_a": len(records),
            "expected_b": 27,
            "observed_b": len(records_b),
            "condition_ids": sorted(record["condition_id"] for record in records),
        },
        "cohort_problems": problems,
        "selection": selection,
        "repetition": repetition,
        "learning": {
            "self_learning_passes": self_learning_passes,
            "self_tail_passes": self_tail_passes,
            "required_of_three": 2,
            "status": "pass" if learning_ok else "fail",
            "graph_anomalies": graph_anomalies,
            "graph_anomaly_note": (
                "graph-branch tail anomalies are diagnosed and reported; the fixed "
                "candidate budget is unchanged"
            ),
        },
        "evidence_sha256": digest,
        "test_observations_used": False,
        "frozen": True,
        "status": "pass" if not problems else "fail",
    }
    admission["admission_id"] = protocol.content_sha256(admission)
    return admission


def verify_admission(
    admission: Mapping[str, Any],
    *,
    dataset: str,
    records: Sequence[Mapping[str, Any]],
    predictions_a: Mapping[str, np.ndarray],
    predictions_b: Mapping[str, np.ndarray],
    device: str,
) -> Dict[str, Any]:
    """Re-derive the admission digest from saved evidence before test access."""
    problems: List[str] = []
    if admission.get("kind") != "t007-validation-admission":
        problems.append("the supplied artifact is not a T007 validation admission")
    if admission.get("scientific_version") != protocol.SCIENTIFIC_VERSION:
        problems.append("the admission uses another scientific version")
    if admission.get("dataset") != dataset:
        problems.append("the admission belongs to another dataset")
    if admission.get("freeze_broken") or admission.get("frozen") is not True:
        problems.append("the admission is not marked frozen")
    if admission.get("status") != "pass":
        problems.append("the admission itself did not pass")
    if admission.get("test_observations_used") is not False:
        problems.append("the admission records earlier test access")
    indexed_a = index_records(records)
    indexed_b = index_records([r for r in records if r.get("repeat") == "b"])
    repetition = repetition_checks(
        indexed_a, indexed_b, predictions_a, predictions_b, device=device
    )
    selection = select_alpha([record for record in records if record.get("repeat") == "a"])
    prediction_hashes = {
        _slug(record): str(record["validation"]["prediction_sha256"])
        for record in records
        if record.get("repeat") == "a"
    }
    prediction_hashes.update(
        {
            _slug(record): str(record["validation"]["prediction_sha256"])
            for record in records
            if record.get("repeat") == "b"
        }
    )
    digest = admission_digest(
        dataset, list(records), prediction_hashes, selection, repetition
    )
    if digest != admission.get("evidence_sha256"):
        problems.append("the admission evidence digest does not match saved evidence")
    if float(selection["selected_alpha"]) != float(
        admission.get("selection", {}).get("selected_alpha", float("nan"))
    ):
        problems.append("the frozen selected alpha does not match re-selection")
    expected_id = protocol.content_sha256(
        {key: value for key, value in admission.items() if key != "admission_id"}
    )
    if expected_id != admission.get("admission_id"):
        problems.append("the admission record was modified after it was frozen")
    return {
        "status": "pass" if not problems else "fail",
        "problems": problems,
        "recomputed_digest": digest,
        "selection": selection,
        "repetition": repetition,
    }
