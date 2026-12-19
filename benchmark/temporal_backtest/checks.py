"""P02-T013 纯 NumPy 报告指标核查、排名/跨期判定计算与脱机 recompute。

严格边界：
1. 本模块严禁导入 ``torch``、``pandas``、``pyarrow`` 或 ``psutil``；
2. 既作为 ``report.py`` 的统一纯 NumPy 指标与判定引擎，也独立承担脱机 ``recompute``；
3. ``recompute_delivery`` 严禁访问 ``dataset/`` 源 parquet 文件或重训模型，仅从交付目录中
   保存的预测数组、标签、掩码、选模、锁定清单与基线数组完成全量校验与 1e-12 复算。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from benchmark.nograph_baseline import metrics as p01_metrics
from benchmark.nograph_baseline import protocol as p01

from . import matrix, protocol


def safe_array_key(trajectory_id: str) -> str:
    return str(trajectory_id).replace("-", "_")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def summary_stats(values: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "std": None,
            "min": None,
            "max": None,
            "range": None,
        }
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr, ddof=0)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "range": float(np.max(arr) - np.min(arr)),
    }


def _relative_mae_gain(model_mae: float, ref_mae: float) -> Optional[float]:
    if not (math.isfinite(model_mae) and math.isfinite(ref_mae)) or ref_mae == 0.0:
        return None
    return float((ref_mae - model_mae) / ref_mae)


def _relative_rmse_change(model_rmse: float, ref_rmse: float) -> Optional[float]:
    if not (math.isfinite(model_rmse) and math.isfinite(ref_rmse)) or ref_rmse == 0.0:
        return None
    return float((model_rmse - ref_rmse) / ref_rmse)


def compute_split_prediction_metrics(
    pred: np.ndarray,
    gold: np.ndarray,
    *,
    fold: str,
    split_name: str,
    activity_masks: Mapping[str, np.ndarray],
    constant_masks: Mapping[str, np.ndarray],
    baseline_preds: Optional[Mapping[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """纯 NumPy 计算单个预测数组在指定折/split（validation 或 eval）上的全部分层指标。"""
    if split_name not in ("validation", protocol.EVAL_SPLIT_NAME):
        raise protocol.T013Error(
            f"T013 only permits 'validation' and 'eval' splits, got {split_name!r}"
        )
    definition = p01.resolve_split(fold)
    starts = definition.starts_for(split_name)
    pred64 = np.asarray(pred, dtype=np.float64)
    gold64 = np.asarray(gold, dtype=np.float64)
    if pred64.shape != gold64.shape:
        raise protocol.T013Error(f"prediction shape {pred64.shape} != gold shape {gold64.shape}")
    if not (np.isfinite(pred64).all() and np.isfinite(gold64).all()):
        raise protocol.T013Error(f"non-finite values in fold {fold} {split_name} evaluation")

    overall = p01_metrics.error_metrics(pred64, gold64)
    clipped = np.maximum(pred64, 0.0)
    clipped_overall = p01_metrics.error_metrics(clipped, gold64)

    act_groups = p01_metrics.masked_group_metrics(
        pred64,
        gold64,
        activity_masks,
        global_absolute=overall["absolute_error_sum"],
        global_squared=overall["squared_error_sum"],
    )
    const_groups = p01_metrics.masked_group_metrics(
        pred64,
        gold64,
        constant_masks,
        global_absolute=overall["absolute_error_sum"],
        global_squared=overall["squared_error_sum"],
    )
    balanced = p01_metrics.balanced_activity_mae(
        act_groups, group_names=definition.activity_group_names
    )
    horizons = p01_metrics.horizon_metrics(pred64, gold64)
    windows = p01_metrics.window_metrics(pred64, gold64, starts)

    result: Dict[str, Any] = {
        "split": split_name,
        "fold": fold,
        "MAE": float(overall["MAE"]),
        "MSE": float(overall["MSE"]),
        "RMSE": float(overall["RMSE"]),
        "elements": int(overall["elements"]),
        "negative_prediction_ratio": float(overall["negative_prediction_ratio"]),
        "clipped_nonnegative": {
            "MAE": float(clipped_overall["MAE"]),
            "MSE": float(clipped_overall["MSE"]),
            "RMSE": float(clipped_overall["RMSE"]),
            "MAE_diff_clipped_minus_raw": float(
                clipped_overall["MAE"] - float(overall["MAE"])
            ),
        },
        "balanced_activity_group_MAE": balanced.get("balanced_activity_group_MAE"),
        "activity_groups": act_groups,
        "constant_groups": const_groups,
        "horizons": horizons,
        "windows": windows,
    }

    if baseline_preds is not None:
        vs_baselines: Dict[str, Any] = {}
        for base_name, base_arr in sorted(baseline_preds.items()):
            base_overall = p01_metrics.error_metrics(base_arr, gold64)
            b_mae = float(base_overall["MAE"])
            b_mse = float(base_overall["MSE"])
            b_rmse = float(base_overall["RMSE"])
            vs_baselines[base_name] = {
                "baseline_MAE": b_mae,
                "baseline_MSE": b_mse,
                "baseline_RMSE": b_rmse,
                "MAE_diff_model_minus_baseline": float(overall["MAE"]) - b_mae,
                "RMSE_diff_model_minus_baseline": float(overall["RMSE"]) - b_rmse,
                "relative_MAE_gain": _relative_mae_gain(float(overall["MAE"]), b_mae),
                "relative_RMSE_change": _relative_rmse_change(float(overall["RMSE"]), b_rmse),
            }
        result["vs_baselines"] = vs_baselines
        if "LastValue" in vs_baselines:
            result["MAE_gain_vs_LastValue"] = vs_baselines["LastValue"]["relative_MAE_gain"]
            result["RMSE_change_vs_LastValue"] = vs_baselines["LastValue"]["relative_RMSE_change"]
    return result


def compute_cross_seed_summaries(
    a_records: Mapping[str, Mapping[str, Any]],
    selections: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    """按 6 个 ``(fold, model)`` 块汇总 3 个 ``a`` seed 的均值/中位/标准差/极差/最差 seed 表现。"""
    summaries: Dict[str, Any] = {}
    for block in matrix.all_blocks():
        sel = selections[block.block_id]
        seed_rows: List[Dict[str, Any]] = []
        for seed in protocol.MODEL_SEEDS:
            tid = matrix.effective_a_trajectory_id(block, seed, sel)
            rec = a_records[tid]
            val_m = rec["splits"]["validation"]
            eval_m = rec["splits"][protocol.EVAL_SPLIT_NAME]
            seed_rows.append(
                {
                    "model_seed": int(seed),
                    "trajectory_id": tid,
                    "validation_MAE": float(val_m["MAE"]),
                    "validation_MSE": float(val_m["MSE"]),
                    "validation_RMSE": float(val_m["RMSE"]),
                    "eval_MAE": float(eval_m["MAE"]),
                    "eval_MSE": float(eval_m["MSE"]),
                    "eval_RMSE": float(eval_m["RMSE"]),
                    "validation_MAE_gain_vs_LastValue": val_m.get("MAE_gain_vs_LastValue"),
                    "eval_MAE_gain_vs_LastValue": eval_m.get("MAE_gain_vs_LastValue"),
                    "eval_RMSE_change_vs_LastValue": eval_m.get("RMSE_change_vs_LastValue"),
                    "eval_clipped_MAE": float(eval_m["clipped_nonnegative"]["MAE"]),
                    "eval_negative_prediction_ratio": float(eval_m["negative_prediction_ratio"]),
                }
            )

        # 最差 seed（以 eval MAE 最大判定，精确平局取较小 seed）
        worst = max(seed_rows, key=lambda r: (r["eval_MAE"], -r["model_seed"]))
        best_eval = min(seed_rows, key=lambda r: (r["eval_MAE"], r["model_seed"]))

        summaries[block.block_id] = {
            "block_id": block.block_id,
            "fold": block.fold,
            "model": block.model,
            "selected_learning_rate": float(sel["selected_learning_rate"]),
            "per_seed": seed_rows,
            "validation": {
                "MAE": summary_stats([r["validation_MAE"] for r in seed_rows]),
                "MSE": summary_stats([r["validation_MSE"] for r in seed_rows]),
                "RMSE": summary_stats([r["validation_RMSE"] for r in seed_rows]),
                "MAE_gain_vs_LastValue": summary_stats(
                    [float(r["validation_MAE_gain_vs_LastValue"]) for r in seed_rows if r["validation_MAE_gain_vs_LastValue"] is not None]
                ),
            },
            protocol.EVAL_SPLIT_NAME: {
                "MAE": summary_stats([r["eval_MAE"] for r in seed_rows]),
                "MSE": summary_stats([r["eval_MSE"] for r in seed_rows]),
                "RMSE": summary_stats([r["eval_RMSE"] for r in seed_rows]),
                "MAE_gain_vs_LastValue": summary_stats(
                    [float(r["eval_MAE_gain_vs_LastValue"]) for r in seed_rows if r["eval_MAE_gain_vs_LastValue"] is not None]
                ),
                "RMSE_change_vs_LastValue": summary_stats(
                    [float(r["eval_RMSE_change_vs_LastValue"]) for r in seed_rows if r["eval_RMSE_change_vs_LastValue"] is not None]
                ),
                "clipped_MAE": summary_stats([r["eval_clipped_MAE"] for r in seed_rows]),
            },
            "worst_seed_eval": dict(worst),
            "best_seed_eval": dict(best_eval),
        }
    return summaries


def compute_rank_shifts(
    cross_seed_summaries: Mapping[str, Mapping[str, Any]],
    fold_baseline_scores: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> Dict[str, Any]:
    """计算同折模型间及同模型内 3 个 seed 从 validation 到 eval 的排名变化。"""
    between_models: Dict[str, Any] = {}
    for fold in protocol.FOLDS:
        # 1. 仅三神经模型跨 seed 均值与中位数排名
        neural_entries: List[Dict[str, Any]] = []
        for model in protocol.MODELS:
            s = cross_seed_summaries[f"{fold}:{model}"]
            neural_entries.append(
                {
                    "model": model,
                    "val_mean_MAE": float(s["validation"]["MAE"]["mean"]),
                    "val_median_MAE": float(s["validation"]["MAE"]["median"]),
                    "eval_mean_MAE": float(s[protocol.EVAL_SPLIT_NAME]["MAE"]["mean"]),
                    "eval_median_MAE": float(s[protocol.EVAL_SPLIT_NAME]["MAE"]["median"]),
                }
            )
        val_mean_order = sorted(neural_entries, key=lambda x: (x["val_mean_MAE"], x["model"]))
        eval_mean_order = sorted(neural_entries, key=lambda x: (x["eval_mean_MAE"], x["model"]))
        val_med_order = sorted(neural_entries, key=lambda x: (x["val_median_MAE"], x["model"]))
        eval_med_order = sorted(neural_entries, key=lambda x: (x["eval_median_MAE"], x["model"]))

        val_mean_rank = {x["model"]: idx + 1 for idx, x in enumerate(val_mean_order)}
        eval_mean_rank = {x["model"]: idx + 1 for idx, x in enumerate(eval_mean_order)}
        val_med_rank = {x["model"]: idx + 1 for idx, x in enumerate(val_med_order)}
        eval_med_rank = {x["model"]: idx + 1 for idx, x in enumerate(eval_med_order)}

        neural_shifts = []
        for item in neural_entries:
            m = item["model"]
            neural_shifts.append(
                {
                    **item,
                    "mean_MAE_validation_rank": val_mean_rank[m],
                    "mean_MAE_eval_rank": eval_mean_rank[m],
                    "mean_MAE_rank_delta": eval_mean_rank[m] - val_mean_rank[m],
                    "median_MAE_validation_rank": val_med_rank[m],
                    "median_MAE_eval_rank": eval_med_rank[m],
                    "median_MAE_rank_delta": eval_med_rank[m] - val_med_rank[m],
                }
            )

        # 2. 含 6 基线的全方法并列排名（基于神经模型跨 seed mean MAE）
        all_methods: List[Dict[str, Any]] = [
            {
                "name": x["model"],
                "kind": "neural_mean",
                "validation_MAE": x["val_mean_MAE"],
                "eval_MAE": x["eval_mean_MAE"],
            }
            for x in neural_entries
        ]
        for b_name in sorted(fold_baseline_scores[fold]["validation"].keys()):
            all_methods.append(
                {
                    "name": b_name,
                    "kind": "baseline",
                    "validation_MAE": float(fold_baseline_scores[fold]["validation"][b_name]["MAE"]),
                    "eval_MAE": float(fold_baseline_scores[fold][protocol.EVAL_SPLIT_NAME][b_name]["MAE"]),
                }
            )
        all_val_ord = sorted(all_methods, key=lambda x: (x["validation_MAE"], x["name"]))
        all_eval_ord = sorted(all_methods, key=lambda x: (x["eval_MAE"], x["name"]))
        all_val_r = {x["name"]: idx + 1 for idx, x in enumerate(all_val_ord)}
        all_eval_r = {x["name"]: idx + 1 for idx, x in enumerate(all_eval_ord)}

        between_models[fold] = {
            "neural_only": neural_shifts,
            "validation_mean_order": [x["model"] for x in val_mean_order],
            "eval_mean_order": [x["model"] for x in eval_mean_order],
            "validation_median_order": [x["model"] for x in val_med_order],
            "eval_median_order": [x["model"] for x in eval_med_order],
            "with_baselines": [
                {
                    **x,
                    "validation_rank": all_val_r[x["name"]],
                    "eval_rank": all_eval_r[x["name"]],
                    "rank_delta": all_eval_r[x["name"]] - all_val_r[x["name"]],
                }
                for x in all_methods
            ],
        }

    # 3. 同模型内部 3 个 seed 排名变化
    within_model_seeds: Dict[str, Any] = {}
    for block in matrix.all_blocks():
        rows = list(cross_seed_summaries[block.block_id]["per_seed"])
        val_ord = sorted(rows, key=lambda r: (r["validation_MAE"], r["model_seed"]))
        eval_ord = sorted(rows, key=lambda r: (r["eval_MAE"], r["model_seed"]))
        val_r = {r["model_seed"]: idx + 1 for idx, r in enumerate(val_ord)}
        eval_r = {r["model_seed"]: idx + 1 for idx, r in enumerate(eval_ord)}

        val_mse_ord = sorted(rows, key=lambda r: (r["validation_MSE"], r["model_seed"]))
        eval_mse_ord = sorted(rows, key=lambda r: (r["eval_MSE"], r["model_seed"]))
        val_mse_r = {r["model_seed"]: idx + 1 for idx, r in enumerate(val_mse_ord)}
        eval_mse_r = {r["model_seed"]: idx + 1 for idx, r in enumerate(eval_mse_ord)}

        per_seed = [
            {
                "model_seed": int(r["model_seed"]),
                "trajectory_id": r["trajectory_id"],
                "validation_MAE": r["validation_MAE"],
                "eval_MAE": r["eval_MAE"],
                "MAE_validation_rank": val_r[r["model_seed"]],
                "MAE_eval_rank": eval_r[r["model_seed"]],
                "MAE_rank_delta": eval_r[r["model_seed"]] - val_r[r["model_seed"]],
                "validation_MSE": r["validation_MSE"],
                "eval_MSE": r["eval_MSE"],
                "MSE_validation_rank": val_mse_r[r["model_seed"]],
                "MSE_eval_rank": eval_mse_r[r["model_seed"]],
                "MSE_rank_delta": eval_mse_r[r["model_seed"]] - val_mse_r[r["model_seed"]],
            }
            for r in rows
        ]
        within_model_seeds[block.block_id] = {
            "fold": block.fold,
            "model": block.model,
            "validation_MAE_order": [int(r["model_seed"]) for r in val_ord],
            "eval_MAE_order": [int(r["model_seed"]) for r in eval_ord],
            "validation_MSE_order": [int(r["model_seed"]) for r in val_mse_ord],
            "eval_MSE_order": [int(r["model_seed"]) for r in eval_mse_ord],
            "per_seed": per_seed,
        }

    return {
        "between_models": between_models,
        "within_model_seeds": within_model_seeds,
    }


def compute_cross_period_judgments(
    cross_seed_summaries: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    """按 P01 §6.2 与 T013 §5 判断每模型两折跨期均值正收益及 RMSE 恶化 <= 1%。"""
    judgments: Dict[str, Any] = {}
    for model in protocol.MODELS:
        sum_a = cross_seed_summaries[f"A:{model}"][protocol.EVAL_SPLIT_NAME]
        sum_b = cross_seed_summaries[f"B:{model}"][protocol.EVAL_SPLIT_NAME]
        gain_a = sum_a["MAE_gain_vs_LastValue"]["mean"]
        gain_b = sum_b["MAE_gain_vs_LastValue"]["mean"]
        rmse_a = sum_a["RMSE_change_vs_LastValue"]["mean"]
        rmse_b = sum_b["RMSE_change_vs_LastValue"]["mean"]

        both_pos = bool(
            gain_a is not None and gain_b is not None and float(gain_a) > 0.0 and float(gain_b) > 0.0
        )
        two_fold_mean_gain = (
            0.5 * (float(gain_a) + float(gain_b))
            if gain_a is not None and gain_b is not None
            else None
        )
        rmse_ok = bool(
            rmse_a is not None
            and rmse_b is not None
            and float(rmse_a) <= protocol.RMSE_DEGRADATION_MAX
            and float(rmse_b) <= protocol.RMSE_DEGRADATION_MAX
        )
        judgments[model] = {
            "model": model,
            "primary_reference": "LastValue",
            "fold_A_mean_eval_MAE_gain_vs_LastValue": gain_a,
            "fold_B_mean_eval_MAE_gain_vs_LastValue": gain_b,
            "two_fold_mean_eval_MAE_gain": two_fold_mean_gain,
            "both_folds_positive_eval_MAE_gain": both_pos,
            "fold_A_mean_eval_RMSE_change_vs_LastValue": rmse_a,
            "fold_B_mean_eval_RMSE_change_vs_LastValue": rmse_b,
            "both_folds_rmse_degradation_within_1pct": rmse_ok,
            "supports_cross_period_positive_evidence": both_pos,
            "evidence_boundary": (
                "Fold A and Fold B overlap temporally and lie within main-split training observations; "
                "results constitute development_backtest evidence only, not a replacement for the "
                "main evaluation period or evidence of external graph gain."
            ),
        }
    return judgments


def compute_pair_repetition_metrics(
    pairs_spec: Sequence[Mapping[str, Any]],
    predictions_a_and_b: Mapping[str, Mapping[str, np.ndarray]],
    targets_by_fold: Mapping[str, np.ndarray],
    device_by_id: Mapping[str, str],
    *,
    split_name: str,
) -> Dict[str, Any]:
    """纯 NumPy 核算全部 18 对 a/b 在指定 split（validation 或 eval）上的重复性。"""
    rows: List[Dict[str, Any]] = []
    reasons: List[str] = []
    for pair in pairs_spec:
        fold = str(pair["fold"])
        a_id = str(pair["trajectory_a"])
        b_id = str(pair["trajectory_b"])
        gold = np.asarray(targets_by_fold[fold], dtype=np.float64)
        pred_a = np.asarray(predictions_a_and_b[a_id][split_name], dtype=np.float64)
        pred_b = np.asarray(predictions_a_and_b[b_id][split_name], dtype=np.float64)
        dev_a = str(device_by_id[a_id])
        dev_b = str(device_by_id[b_id])
        same_backend = dev_a == dev_b and dev_a in protocol.DEVICES
        tol = protocol.repetition_tolerance_for_device(dev_a) if same_backend else float("nan")

        a_mae = float(p01_metrics.error_metrics(pred_a, gold)["MAE"])
        b_mae = float(p01_metrics.error_metrics(pred_b, gold)["MAE"])
        max_abs = float(np.max(np.abs(pred_a - pred_b))) if pred_a.size else 0.0
        norm_diff = abs(a_mae - b_mae) / max(1.0, a_mae, b_mae)
        ok = bool(
            same_backend
            and math.isfinite(norm_diff)
            and math.isfinite(max_abs)
            and norm_diff <= tol
        )
        if not ok:
            reasons.append(
                f"{pair['pair_id']} ({split_name}): norm_diff={norm_diff:.6g}, tol={tol}"
            )
        rows.append(
            {
                "pair_id": pair["pair_id"],
                "block_id": pair["block_id"],
                "fold": fold,
                "model": pair["model"],
                "model_seed": int(pair["model_seed"]),
                "trajectory_a": a_id,
                "trajectory_b": b_id,
                "split": split_name,
                "device_a": dev_a,
                "device_b": dev_b,
                "a_MAE": a_mae,
                "b_MAE": b_mae,
                "normalized_MAE_diff": float(norm_diff),
                "max_abs_prediction_diff": float(max_abs),
                "tolerance": float(tol) if math.isfinite(tol) else None,
                "status": "pass" if ok else "fail",
            }
        )
    all_ok = len(rows) == protocol.LOCKED_PAIR_COUNT and all(r["status"] == "pass" for r in rows)
    return {
        "split": split_name,
        "required_pairs": protocol.LOCKED_PAIR_COUNT,
        "passed_pairs": sum(1 for r in rows if r["status"] == "pass"),
        "status": "pass" if all_ok else "fail",
        "pairs": rows,
        "reasons": reasons,
    }


def _assert_no_test_split_keys(obj: Any, path: str = "report", *, found: Optional[List[str]] = None) -> List[str]:
    hits = found if found is not None else []
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if str(k) == "test":
                hits.append(f"{path}.{k}")
            if str(k) == "split" and v == "test":
                hits.append(f"{path}.{k}==test")
            _assert_no_test_split_keys(v, f"{path}.{k}", found=hits)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_test_split_keys(item, f"{path}[{idx}]", found=hits)
    return hits


def _tree_diff(
    actual: Any,
    expected: Any,
    path: str,
    tolerance: float,
    diffs: List[str],
    limit: int = 30,
) -> None:
    if len(diffs) >= limit:
        return
    if isinstance(actual, Mapping) and isinstance(expected, Mapping):
        if set(actual) != set(expected):
            diffs.append(
                f"{path}: keys differ (missing={sorted(set(expected) - set(actual))}, "
                f"extra={sorted(set(actual) - set(expected))})"
            )
            return
        for key in sorted(actual):
            _tree_diff(actual[key], expected[key], f"{path}.{key}", tolerance, diffs, limit)
        return
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        if len(actual) != len(expected):
            diffs.append(f"{path}: list length {len(actual)} != {len(expected)}")
            return
        for idx, (left, right) in enumerate(zip(actual, expected)):
            _tree_diff(left, right, f"{path}[{idx}]", tolerance, diffs, limit)
        return
    if _is_number(actual) and _is_number(expected):
        if not (math.isfinite(float(actual)) and math.isfinite(float(expected))):
            diffs.append(f"{path}: non-finite number")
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
            d, where = _max_numeric_diff(actual[key], expected[key], f"{path}.{key}")
            if d > best[0]:
                best = (d, where)
        return best
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        for idx, (left, right) in enumerate(zip(actual, expected)):
            d, where = _max_numeric_diff(left, right, f"{path}[{idx}]")
            if d > best[0]:
                best = (d, where)
        return best
    if _is_number(actual) and _is_number(expected):
        return abs(float(actual) - float(expected)), path
    return best


def _fail_recompute(reasons: Sequence[str], **extra: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "operation": "t013-recompute",
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "saved_only": True,
        "source_parquet_touched": False,
        "model_refit": False,
        "passed": False,
        "reasons": list(reasons),
    }
    out.update(extra)
    return out


def _write_exclusive(path: Path, delivery: Path, payload: Any) -> None:
    target = Path(path)
    if target.exists():
        raise protocol.T013Error(f"refusing to overwrite existing output: {target}")
    resolved = target.resolve()
    base = Path(delivery).resolve()
    if resolved == base or base in resolved.parents:
        raise protocol.T013Error("recompute --output path must not be inside delivery directory")
    protocol.write_json_atomic(target, payload)


def recompute_delivery(
    delivery_dir: Path,
    *,
    tolerance: float = protocol.RECOMPUTE_TOLERANCE,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """纯 NumPy 脱机复算（不读原始 parquet、不重训、不导入 torch/pandas）。"""
    delivery = Path(delivery_dir)
    reasons: List[str] = []

    required_files = (
        protocol.DELIVERY_FILES["config"],
        protocol.DELIVERY_FILES["plan"],
        protocol.DELIVERY_FILES["lock"],
        protocol.DELIVERY_FILES["selection"],
        protocol.DELIVERY_FILES["report"],
        protocol.DELIVERY_FILES["report_arrays"],
        protocol.DELIVERY_FILES["report_provenance"],
        protocol.DELIVERY_FILES["report_manifest"],
    )
    for rel in required_files:
        if not (delivery / rel).is_file():
            return _fail_recompute([f"missing required delivered file: {rel}"])

    try:
        lock_doc = json.loads((delivery / protocol.DELIVERY_FILES["lock"]).read_text(encoding="utf-8"))
        selection_doc = json.loads((delivery / protocol.DELIVERY_FILES["selection"]).read_text(encoding="utf-8"))
        report_doc = json.loads((delivery / protocol.DELIVERY_FILES["report"]).read_text(encoding="utf-8"))
        manifest_doc = json.loads((delivery / protocol.DELIVERY_FILES["report_manifest"]).read_text(encoding="utf-8"))
    except Exception as exc:
        return _fail_recompute([f"cannot read delivered JSON evidence: {exc}"])

    # 1. 校验 manifest 文件哈希清单（严防删件/篡改）
    manifest_files = manifest_doc.get("files") or {}
    for rel_required in (
        protocol.DELIVERY_FILES["lock"],
        protocol.DELIVERY_FILES["selection"],
        protocol.DELIVERY_FILES["report"],
        protocol.DELIVERY_FILES["report_arrays"],
        protocol.DELIVERY_FILES["report_provenance"],
    ):
        if rel_required not in manifest_files:
            reasons.append(f"artifacts-sha256.json does not cover {rel_required}")
    for rel_path, expected_entry in manifest_files.items():
        rel_obj = Path(rel_path)
        if rel_obj.is_absolute() or ".." in rel_obj.parts:
            reasons.append(f"invalid manifest relative path {rel_path!r}")
            continue
        target = delivery / rel_obj
        if not target.is_file():
            reasons.append(f"manifest target missing: {rel_path}")
        else:
            expected_sha = expected_entry.get("sha256") if isinstance(expected_entry, Mapping) else expected_entry
            if protocol.sha256_file(target) != expected_sha:
                reasons.append(f"artifact sha256 mismatch: {rel_path}")

    # 2. 校验 lock.json、selection.json 与 report.json 自洽与摘要完整性
    lock_body = {k: v for k, v in lock_doc.items() if k not in ("lock_sha256", "locked_at")}
    if lock_doc.get("lock_sha256") != protocol.content_sha256(lock_body):
        reasons.append("lock.json lock_sha256 does not match its content")
    if not lock_doc.get("eval_unlocked"):
        reasons.append("lock.json eval_unlocked is not True")
    if (lock_doc.get("validation_repetition_gate") or {}).get("status") != "pass":
        reasons.append("lock.json validation_repetition_gate is not pass")

    sel_body = {k: v for k, v in selection_doc.items() if k not in ("selection_sha256", "recorded")}
    if selection_doc.get("selection_sha256") != protocol.content_sha256(sel_body):
        reasons.append("selection.json selection_sha256 does not match its content")

    rep_body = {k: v for k, v in report_doc.items() if k not in ("report_sha256", "generated_at")}
    if report_doc.get("report_sha256") != protocol.content_sha256(rep_body):
        reasons.append("report.json report_sha256 does not match its content")
    if report_doc.get("lock_sha256") != lock_doc.get("lock_sha256"):
        reasons.append("report.json lock_sha256 differs from lock.json")
    if report_doc.get("scientific_version") != protocol.SCIENTIFIC_VERSION:
        reasons.append("report.json scientific_version mismatch")
    if report_doc.get("evidence_role") != protocol.EVIDENCE_ROLE:
        reasons.append("report.json evidence_role must be development_backtest")

    test_hits = _assert_no_test_split_keys(report_doc)
    if test_hits:
        reasons.append(f"forbidden 'test' split key(s) in report.json: {test_hits[:10]}")

    # 3. 核验锁定清单中全部 36 条 a/b 轨迹和选模 history 最早轮次与文件哈希
    selections = lock_doc.get("selections") or {}
    if len(selections) != protocol.TOTAL_BLOCKS:
        reasons.append(f"lock.json must have {protocol.TOTAL_BLOCKS} blocks")
    locked_trajs = lock_doc.get("trajectories") or {}
    for tid in list(lock_doc.get("locked_a_ids") or []) + list(lock_doc.get("locked_b_ids") or []):
        t_meta = locked_trajs.get(tid)
        if not t_meta:
            reasons.append(f"lock.json missing trajectory {tid}")
            continue
        t_dir = delivery / "trajectories" / tid
        for file_key, sha_field in (
            ("history", "history_sha256"),
            ("best_weights", "best_weights_sha256"),
            ("arrays", "arrays_sha256"),
        ):
            fpath = t_dir / protocol.TRAJECTORY_FILES[file_key]
            if not fpath.is_file():
                reasons.append(f"{tid}: missing {protocol.TRAJECTORY_FILES[file_key]}")
            elif protocol.sha256_file(fpath) != t_meta.get(sha_field):
                reasons.append(f"{tid}: {file_key} sha256 differs from lock.json")
        hist_path = t_dir / protocol.TRAJECTORY_FILES["history"]
        if hist_path.is_file():
            try:
                hist_doc = json.loads(hist_path.read_text(encoding="utf-8"))
                epochs_list = list(hist_doc.get("epochs") or [])
                mses = [float(r["validation_MSE"]) for r in epochs_list]
                earliest = mses.index(min(mses)) + 1
                if int(t_meta.get("best_epoch", -1)) != earliest:
                    reasons.append(
                        f"{tid}: lock best_epoch {t_meta.get('best_epoch')} != history earliest {earliest}"
                    )
            except Exception as exc:
                reasons.append(f"{tid}: cannot verify history earliest epoch ({exc})")

    if reasons:
        payload = _fail_recompute(reasons[:40])
        if output_path is not None:
            _write_exclusive(output_path, delivery, payload)
        return payload

    # 4. 纯 NumPy 加载 report/arrays.npz 并重算一切指标、重复差、排名与判定
    try:
        with np.load(delivery / protocol.DELIVERY_FILES["report_arrays"], allow_pickle=False) as loaded:
            arrays = {key: np.array(loaded[key]) for key in loaded.files}
    except Exception as exc:
        return _fail_recompute([f"cannot load report/arrays.npz: {exc}"])

    diffs: List[str] = []
    pairs_spec = matrix.resolved_a_and_b_pairs(selections)
    locked_a_ids = [p["trajectory_a"] for p in pairs_spec]
    locked_b_ids = [p["trajectory_b"] for p in pairs_spec]

    targets_val: Dict[str, np.ndarray] = {}
    targets_eval: Dict[str, np.ndarray] = {}
    fold_baseline_scores: Dict[str, Dict[str, Dict[str, Any]]] = {}
    baseline_preds_by_fold_split: Dict[Tuple[str, str], Dict[str, np.ndarray]] = {}
    act_masks_by_fold: Dict[str, Dict[str, np.ndarray]] = {}
    const_masks_by_fold: Dict[str, Dict[str, np.ndarray]] = {}

    for fold in protocol.FOLDS:
        definition = p01.resolve_split(fold)
        scope = definition.scope_label
        val_gold = arrays.get(f"fold_{fold}__validation_targets")
        eval_gold = arrays.get(f"fold_{fold}__eval_targets")
        if val_gold is None or eval_gold is None:
            reasons.append(f"fold {fold}: missing saved validation/eval targets")
            continue
        targets_val[fold] = val_gold
        targets_eval[fold] = eval_gold

        act_masks = {
            f"{scope}_{name}": arrays[f"fold_{fold}__mask__activity_{scope}_{name}"]
            for name in p01.ACTIVITY_GROUP_NAMES
            if f"fold_{fold}__mask__activity_{scope}_{name}" in arrays
        }
        const_masks = {
            f"constant_{scope}": arrays[f"fold_{fold}__mask__constant_{scope}"],
            f"nonconstant_{scope}": arrays[f"fold_{fold}__mask__nonconstant_{scope}"],
        }
        if len(act_masks) != 4 or any(v is None for v in const_masks.values()):
            reasons.append(f"fold {fold}: missing activity/constant masks in arrays.npz")
            continue
        act_masks_by_fold[fold] = act_masks
        const_masks_by_fold[fold] = const_masks

        fold_baseline_scores[fold] = {"validation": {}, protocol.EVAL_SPLIT_NAME: {}}
        baseline_names = tuple(definition.naive_methods) + ("SharedRidge",)
        for split_name, gold_arr in (("validation", val_gold), (protocol.EVAL_SPLIT_NAME, eval_gold)):
            b_preds: Dict[str, np.ndarray] = {}
            for b_name in baseline_names:
                key = f"fold_{fold}__baseline__{split_name}__{b_name}"
                if key not in arrays:
                    reasons.append(f"missing baseline array {key}")
                    continue
                b_preds[b_name] = arrays[key]
                b_metrics = compute_split_prediction_metrics(
                    arrays[key],
                    gold_arr,
                    fold=fold,
                    split_name=split_name,
                    activity_masks=act_masks,
                    constant_masks=const_masks,
                )
                fold_baseline_scores[fold][split_name][b_name] = b_metrics
                _tree_diff(
                    b_metrics,
                    ((report_doc.get("folds") or {}).get(fold, {}).get("baselines") or {}).get(split_name, {}).get(b_name),
                    f"folds.{fold}.baselines.{split_name}.{b_name}",
                    tolerance,
                    diffs,
                )
            baseline_preds_by_fold_split[(fold, split_name)] = b_preds

    if reasons:
        payload = _fail_recompute(reasons[:40])
        if output_path is not None:
            _write_exclusive(output_path, delivery, payload)
        return payload

    preds_a_b: Dict[str, Dict[str, np.ndarray]] = {}
    device_by_id: Dict[str, str] = {}
    a_records: Dict[str, Dict[str, Any]] = {}
    all_traj_records: Dict[str, Dict[str, Any]] = {}

    cfg_doc = json.loads((delivery / protocol.DELIVERY_FILES["config"]).read_text(encoding="utf-8"))
    default_dev = str(cfg_doc.get("device", "cpu"))

    for tid in locked_a_ids + locked_b_ids:
        t_meta = locked_trajs[tid]
        fold = str(t_meta["fold"])
        skey = safe_array_key(tid)
        v_pred = arrays.get(f"traj__{skey}__validation")
        e_pred = arrays.get(f"traj__{skey}__eval")
        if v_pred is None or e_pred is None:
            reasons.append(f"{tid}: missing validation/eval prediction in arrays.npz")
            continue
        preds_a_b[tid] = {"validation": v_pred, protocol.EVAL_SPLIT_NAME: e_pred}
        # 从轨迹 config 获取实际设备
        t_cfg_path = delivery / "trajectories" / tid / protocol.TRAJECTORY_FILES["config"]
        t_dev = default_dev
        if t_cfg_path.is_file():
            t_dev = str(json.loads(t_cfg_path.read_text(encoding="utf-8")).get("device", default_dev))
        device_by_id[tid] = t_dev

        val_m = compute_split_prediction_metrics(
            v_pred,
            targets_val[fold],
            fold=fold,
            split_name="validation",
            activity_masks=act_masks_by_fold[fold],
            constant_masks=const_masks_by_fold[fold],
            baseline_preds=baseline_preds_by_fold_split[(fold, "validation")],
        )
        eval_m = compute_split_prediction_metrics(
            e_pred,
            targets_eval[fold],
            fold=fold,
            split_name=protocol.EVAL_SPLIT_NAME,
            activity_masks=act_masks_by_fold[fold],
            constant_masks=const_masks_by_fold[fold],
            baseline_preds=baseline_preds_by_fold_split[(fold, protocol.EVAL_SPLIT_NAME)],
        )
        t_rec = {
            "trajectory_id": tid,
            "fold": fold,
            "model": str(t_meta["model"]),
            "model_seed": int(t_meta["model_seed"]),
            "repeat_role": "a" if tid in locked_a_ids else "b",
            "learning_rate": float(t_meta["learning_rate"]),
            "best_epoch": int(t_meta["best_epoch"]),
            "splits": {"validation": val_m, protocol.EVAL_SPLIT_NAME: eval_m},
        }
        all_traj_records[tid] = t_rec
        if tid in locked_a_ids:
            a_records[tid] = t_rec

        saved_traj = (report_doc.get("trajectories") or {}).get(tid) or {}
        _tree_diff(
            t_rec["splits"],
            saved_traj.get("splits"),
            f"trajectories.{tid}.splits",
            tolerance,
            diffs,
        )

    recomputed_val_rep = compute_pair_repetition_metrics(
        pairs_spec, preds_a_b, targets_val, device_by_id, split_name="validation"
    )
    recomputed_eval_rep = compute_pair_repetition_metrics(
        pairs_spec, preds_a_b, targets_eval, device_by_id, split_name=protocol.EVAL_SPLIT_NAME
    )
    _tree_diff(
        recomputed_val_rep,
        (report_doc.get("repetition_checks") or {}).get("validation"),
        "repetition_checks.validation",
        tolerance,
        diffs,
    )
    _tree_diff(
        recomputed_eval_rep,
        (report_doc.get("repetition_checks") or {}).get(protocol.EVAL_SPLIT_NAME),
        "repetition_checks.eval",
        tolerance,
        diffs,
    )

    recomputed_cross_seed = compute_cross_seed_summaries(a_records, selections)
    _tree_diff(
        recomputed_cross_seed,
        report_doc.get("cross_seed_summaries"),
        "cross_seed_summaries",
        tolerance,
        diffs,
    )

    recomputed_ranks = compute_rank_shifts(recomputed_cross_seed, fold_baseline_scores)
    _tree_diff(
        recomputed_ranks,
        report_doc.get("rank_shifts"),
        "rank_shifts",
        tolerance,
        diffs,
    )

    recomputed_judgments = compute_cross_period_judgments(recomputed_cross_seed)
    _tree_diff(
        recomputed_judgments,
        report_doc.get("cross_period_judgments"),
        "cross_period_judgments",
        tolerance,
        diffs,
    )

    all_reasons = (reasons + diffs)[:40]
    max_diff_val, worst_path = _max_numeric_diff(
        {
            "trajectories": {tid: r["splits"] for tid, r in all_traj_records.items()},
            "cross_seed_summaries": recomputed_cross_seed,
            "rank_shifts": recomputed_ranks,
            "cross_period_judgments": recomputed_judgments,
            "repetition_checks": {
                "validation": recomputed_val_rep,
                protocol.EVAL_SPLIT_NAME: recomputed_eval_rep,
            },
        },
        {
            "trajectories": {
                tid: (report_doc.get("trajectories") or {}).get(tid, {}).get("splits")
                for tid in all_traj_records
            },
            "cross_seed_summaries": report_doc.get("cross_seed_summaries"),
            "rank_shifts": report_doc.get("rank_shifts"),
            "cross_period_judgments": report_doc.get("cross_period_judgments"),
            "repetition_checks": report_doc.get("repetition_checks"),
        },
    )
    payload: Dict[str, Any] = {
        "operation": "t013-recompute",
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "evidence_role": protocol.EVIDENCE_ROLE,
        "saved_only": True,
        "source_parquet_touched": False,
        "model_refit": False,
        "passed": not all_reasons and len(a_records) == protocol.LOCKED_A_COUNT,
        "tolerance": float(tolerance),
        "lock_sha256": lock_doc.get("lock_sha256"),
        "report_sha256": report_doc.get("report_sha256"),
        "max_abs_diff": float(max_diff_val),
        "worst_field": worst_path,
        "checked": {
            "blocks": len(selections),
            "locked_a_trajectories": len(a_records),
            "locked_b_trajectories": len(locked_b_ids),
            "validation_pairs": len(recomputed_val_rep["pairs"]),
            "eval_pairs": len(recomputed_eval_rep["pairs"]),
        },
        "reasons": all_reasons,
    }
    if output_path is not None:
        _write_exclusive(output_path, delivery, payload)
        payload["output_path"] = str(output_path)
    return payload
