"""P02-T013 折内参照基线生成与 P01-T007 公开身份/数值硬性对齐。

复用 ``benchmark.nograph_baseline``（``baselines``, ``ridge``, ``metrics``, ``protocol``）
确定性重建 Fold A 与 Fold B 的 ``Zero``、``LastValue``、``WindowMean6``、
``TrainMean18``/``TrainMean21``、``SeasonalNaive12`` 与 ``SharedRidge``。
未解码月份（拟合期不含 eval，评估期不含 2023-04..12）在 36 列缓冲中填充 ``NaN`` 毒丸，
若计算触及禁止列会立即报错。
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional

import numpy as np

from benchmark.nograph_baseline import baselines as p01_baselines
from benchmark.nograph_baseline import metrics as p01_metrics
from benchmark.nograph_baseline import protocol as p01
from benchmark.nograph_baseline import ridge as p01_ridge

from . import data as t013_data
from . import protocol


def _assert_finite_predictions(preds: Mapping[str, np.ndarray], *, label: str) -> None:
    for name, arr in preds.items():
        if not np.isfinite(arr).all():
            raise protocol.T013Error(
                f"{label} baseline {name!r} produced non-finite predictions (possible column leakage)"
            )


def compute_fit_validation_baselines(bundle: t013_data.FoldFitBundle) -> Dict[str, Any]:
    """仅用拟合+验证边界内数据计算当折验证集基线（绝不触碰 eval）。"""
    bundle.assert_no_eval_or_test_labels()
    padded32 = bundle.padded_signal32_for_fit()
    definition = bundle.definition
    stats = p01_ridge.compute_training_stats(padded32, definition=definition)

    val_preds = p01_baselines.naive_predictions(
        padded32,
        definition.validation_starts,
        frozen_train_mean=stats.train_mean_float32,
        train_mean_method=definition.train_mean_method,
    )
    _assert_finite_predictions(val_preds, label=f"fold {bundle.fold} fit-validation")
    val_gold = np.asarray(bundle.validation_targets, dtype=np.float64)

    x_train, y_train = p01_ridge.build_design(padded32, stats, definition.train_starts)
    x_val, y_val = p01_ridge.build_design(padded32, stats, definition.validation_starts)
    candidates = p01_ridge.fit_candidates(x_train, y_train, x_val, y_val, stats, backend="numpy")
    ridge_sel = p01_ridge.select_lambda(candidates)
    ridge_val_pred = np.asarray(ridge_sel["selected_candidate"]["validation_predictions"], dtype=np.float64)
    if ridge_val_pred.ndim == 2:
        ridge_val_pred = ridge_val_pred.reshape(len(definition.validation_starts), bundle.node_count, p01.HORIZON)
    if not np.isfinite(ridge_val_pred).all():
        raise protocol.T013Error(f"fold {bundle.fold}: SharedRidge validation prediction non-finite")

    all_preds: Dict[str, np.ndarray] = {
        name: np.ascontiguousarray(arr.astype(np.float64)) for name, arr in val_preds.items()
    }
    all_preds["SharedRidge"] = np.ascontiguousarray(ridge_val_pred)

    scores = {
        name: p01_metrics.error_metrics(arr, val_gold) for name, arr in all_preds.items()
    }
    naive_val_mse = {name: float(scores[name]["MSE"]) for name in definition.naive_methods}
    ref_choice = p01_baselines.select_references(
        naive_val_mse,
        order=definition.naive_methods,
        ref6_candidates=definition.naive_ref6_methods,
    )
    return {
        "fold": bundle.fold,
        "split": "validation",
        "eval_labels_used": False,
        "train_mean_method": definition.train_mean_method,
        "naive_ref": ref_choice["NaiveRef"],
        "shared_ridge_selected_lambda": float(ridge_sel["selected_lambda"]),
        "scores": scores,
        "predictions": all_preds,
    }


def compute_fold_eval_baselines(
    bundle: t013_data.FoldEvalBundle,
    *,
    verify_p01_reference: bool = False,
) -> Dict[str, Any]:
    """在解锁后计算当折完整 validation 与 eval 基线，并按需与 P01-T007 硬性对齐核验。"""
    definition = bundle.definition
    padded32 = bundle.padded_signal32_for_eval()
    stats = p01_ridge.compute_training_stats(padded32, definition=definition)

    # 1. Naive validation & eval
    val_naive = p01_baselines.naive_predictions(
        padded32,
        definition.validation_starts,
        frozen_train_mean=stats.train_mean_float32,
        train_mean_method=definition.train_mean_method,
    )
    eval_naive = p01_baselines.naive_predictions(
        padded32,
        definition.evaluation_starts,
        frozen_train_mean=stats.train_mean_float32,
        train_mean_method=definition.train_mean_method,
    )
    _assert_finite_predictions(val_naive, label=f"fold {bundle.fold} validation")
    _assert_finite_predictions(eval_naive, label=f"fold {bundle.fold} eval")

    # 2. SharedRidge（仅由当折 train + validation 选择 lambda）
    x_train, y_train = p01_ridge.build_design(padded32, stats, definition.train_starts)
    x_val, y_val = p01_ridge.build_design(padded32, stats, definition.validation_starts)
    candidates = p01_ridge.fit_candidates(x_train, y_train, x_val, y_val, stats, backend="numpy")
    ridge_sel = p01_ridge.select_lambda(candidates)
    selected_cand = ridge_sel["selected_candidate"]
    ridge_val_pred = np.ascontiguousarray(selected_cand["validation_predictions"], dtype=np.float64)
    if ridge_val_pred.ndim == 2:
        ridge_val_pred = ridge_val_pred.reshape(len(definition.validation_starts), bundle.node_count, p01.HORIZON)

    x_eval, _ = p01_ridge.build_design(padded32, stats, definition.evaluation_starts)
    ridge_eval_pred = np.ascontiguousarray(
        p01_ridge.predict_from_standardized(
            x_eval, stats, selected_cand["W"], selected_cand["b"]
        ),
        dtype=np.float64,
    )
    if ridge_eval_pred.ndim == 2:
        ridge_eval_pred = ridge_eval_pred.reshape(len(definition.evaluation_starts), bundle.node_count, p01.HORIZON)
    if not (np.isfinite(ridge_val_pred).all() and np.isfinite(ridge_eval_pred).all()):
        raise protocol.T013Error(f"fold {bundle.fold}: SharedRidge produced non-finite values")

    val_preds: Dict[str, np.ndarray] = {
        name: np.ascontiguousarray(arr.astype(np.float64)) for name, arr in val_naive.items()
    }
    val_preds["SharedRidge"] = ridge_val_pred

    eval_preds: Dict[str, np.ndarray] = {
        name: np.ascontiguousarray(arr.astype(np.float64)) for name, arr in eval_naive.items()
    }
    eval_preds["SharedRidge"] = ridge_eval_pred

    val_gold = np.asarray(bundle.validation_targets, dtype=np.float64)
    eval_gold = np.asarray(bundle.eval_targets, dtype=np.float64)

    val_scores = {name: p01_metrics.error_metrics(arr, val_gold) for name, arr in val_preds.items()}
    eval_scores = {name: p01_metrics.error_metrics(arr, eval_gold) for name, arr in eval_preds.items()}

    naive_val_mse = {name: float(val_scores[name]["MSE"]) for name in definition.naive_methods}
    ref_choice = p01_baselines.select_references(
        naive_val_mse,
        order=definition.naive_methods,
        ref6_candidates=definition.naive_ref6_methods,
    )

    result = {
        "fold": bundle.fold,
        "train_mean_method": definition.train_mean_method,
        "primary_reference": "LastValue",
        "p01_t007_naive_ref": ref_choice["NaiveRef"],
        "shared_ridge_selected_lambda": float(ridge_sel["selected_lambda"]),
        "shared_ridge_candidate_table": ridge_sel["candidate_table"],
        "validation_scores": val_scores,
        "eval_scores": eval_scores,
        "validation_predictions": val_preds,
        "eval_predictions": eval_preds,
        "identity": {
            "dataset": protocol.DATASET,
            "mode": protocol.MODE,
            "nodes": bundle.node_count,
            "node_keys_sha256": bundle.node_keys_sha256,
            "source_sha256": bundle.source_sha256,
        },
        "p01_t007_alignment": {
            "checked": bool(verify_p01_reference),
            "status": "unchecked",
        },
    }
    if verify_p01_reference:
        result["p01_t007_alignment"] = verify_p01_t007_alignment(bundle.fold, result)
    return result


def verify_p01_t007_alignment(
    fold: str,
    baseline_result: Mapping[str, Any],
    *,
    reference: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """硬性核验折内 r0 身份、SharedRidge lambda 与 P01-T007 公开数值一致。"""
    protocol.validate_fold(fold)
    ref_root = dict(reference or protocol.P01_T007_R0_REFERENCE)
    identity = baseline_result.get("identity") or {}
    mismatches: List[str] = []

    if identity.get("dataset") != ref_root["dataset"]:
        mismatches.append(f"dataset {identity.get('dataset')!r} != {ref_root['dataset']!r}")
    if identity.get("mode") != ref_root["mode"]:
        mismatches.append(f"mode {identity.get('mode')!r} != {ref_root['mode']!r}")
    if int(identity.get("nodes", -1)) != int(ref_root["nodes"]):
        mismatches.append(f"nodes {identity.get('nodes')!r} != {ref_root['nodes']!r}")
    if identity.get("source_sha256") != ref_root["source_sha256"]:
        mismatches.append(
            f"r0 demand source_sha256 {identity.get('source_sha256')!r} != "
            f"expected {ref_root['source_sha256']!r}"
        )
    if identity.get("node_keys_sha256") != ref_root["node_keys_sha256"]:
        mismatches.append(
            f"r0 node_keys_sha256 {identity.get('node_keys_sha256')!r} != "
            f"expected {ref_root['node_keys_sha256']!r}"
        )

    fold_ref = ref_root["folds"][fold]
    if baseline_result.get("p01_t007_naive_ref") != fold_ref["naive_ref"]:
        mismatches.append(
            f"fold {fold}: NaiveRef {baseline_result.get('p01_t007_naive_ref')!r} != {fold_ref['naive_ref']!r}"
        )
    if float(baseline_result.get("shared_ridge_selected_lambda", -1.0)) != float(
        fold_ref["selected_lambda"]
    ):
        mismatches.append(
            f"fold {fold}: SharedRidge lambda {baseline_result.get('shared_ridge_selected_lambda')!r} != "
            f"{fold_ref['selected_lambda']!r}"
        )

    checked_metrics: List[Dict[str, Any]] = []

    def _check_group(score_map: Mapping[str, Mapping[str, Any]], expected_map: Mapping[str, Any], split_label: str, metric_key: str) -> None:
        for method, (target_val, atol) in expected_map.items():
            actual_val = (score_map.get(method) or {}).get(metric_key)
            if actual_val is None or not math.isfinite(float(actual_val)):
                mismatches.append(f"fold {fold} {split_label} {method}.{metric_key} is missing or non-finite")
                continue
            diff = abs(float(actual_val) - float(target_val))
            checked_metrics.append(
                {
                    "split": split_label,
                    "method": method,
                    "metric": metric_key,
                    "actual": float(actual_val),
                    "p01_t007_published": float(target_val),
                    "abs_diff": diff,
                    "tolerance": float(atol),
                    "ok": diff <= float(atol),
                }
            )
            if diff > float(atol):
                mismatches.append(
                    f"fold {fold} {split_label} {method}.{metric_key}: actual {actual_val:.6f} "
                    f"!= P01-T007 {target_val} (diff={diff:.6f} > {atol})"
                )

    _check_group(baseline_result["validation_scores"], fold_ref["validation_MSE"], "validation", "MSE")
    _check_group(baseline_result["eval_scores"], fold_ref["eval_MAE"], "eval", "MAE")
    _check_group(baseline_result["eval_scores"], fold_ref["eval_RMSE"], "eval", "RMSE")

    if mismatches:
        raise protocol.T013Error(
            f"P01-T007 baseline alignment failed for fold {fold}: " + "; ".join(mismatches)
        )
    return {
        "checked": True,
        "status": "pass",
        "p01_run_id": fold_ref["p01_run_id"],
        "source_sha256": ref_root["source_sha256"],
        "node_keys_sha256": ref_root["node_keys_sha256"],
        "selected_lambda": float(fold_ref["selected_lambda"]),
        "p01_t007_naive_ref": fold_ref["naive_ref"],
        "checked_metrics": checked_metrics,
    }
