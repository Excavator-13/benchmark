"""只读纯 NumPy 复算（``recompute``）、双轨迹比对（``compare``）与三图乱序汇总（``summarize-shuffled``）。

严格设计边界：
1. 本模块**严禁**导入 ``torch``、``torch_geometric``、``torch_geometric_temporal`` 或 ``pandas``；
2. ``recompute`` 与 ``summarize-shuffled`` **严禁**读取任何 ``dataset/`` 源需求或源图 Parquet 文件，
   仅通过运行/报告目录自身保存的 ``arrays.npz``、``has_nonself_neighbor.npy``、``metrics.json``、
   ``provenance.json``、``graph_identity.json``、``config.json`` 完成逐指标重算与检验；
3. 提供 ``load_run_evidence`` 供选模、诊断与阶段控制器离线读取已持久化证据。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from benchmark.nograph_baseline import metrics as p01_metrics
from benchmark.nograph_baseline import protocol as p01

from . import artifacts, protocol, resources

FORBIDDEN_OFFLINE_IMPORTS = (
    "torch",
    "torch_geometric",
    "torch_geometric_temporal",
    "pandas",
)

ENVIRONMENT_COMPARE_FIELDS = (
    "python_version",
    "platform",
    "device",
    "packages",
)


class CheckError(protocol.ProtocolError):
    """当复算偏差、同条件比对失败或乱序汇总结构损坏时抛出。"""


def _read_optional_json(path: Path) -> Any:
    target = Path(path)
    if not target.is_file():
        return None
    return artifacts.read_json(target)


def compute_grouped_forecast_metrics(
    prediction: np.ndarray,
    targets: np.ndarray,
    *,
    starts: Sequence[int],
    activity_masks: Mapping[str, np.ndarray],
    constant_mask: np.ndarray,
    coverage_mask: np.ndarray,
    node_contexts: np.ndarray,
    baselines: Optional[Mapping[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """根据已保存的四窗口预测、真值、基线及掩码精确计算全部协议报告指标（纯 NumPy）。"""
    pred = np.asarray(prediction, dtype=np.float64)
    gold = np.asarray(targets, dtype=np.float64)
    if pred.shape != gold.shape or pred.ndim != 3:
        raise CheckError(f"prediction/target shape mismatch: {pred.shape} vs {gold.shape}")

    overall = p01_metrics.error_metrics(pred, gold)
    per_window = p01_metrics.window_metrics(pred, gold, starts)
    per_horizon = p01_metrics.horizon_metrics(pred, gold)

    # 活跃度分层 + 常数分组
    group_defs: Dict[str, np.ndarray] = {}
    for name in p01.ACTIVITY_GROUP_NAMES:
        if name in activity_masks:
            group_defs[name] = np.asarray(activity_masks[name], dtype=np.bool_)
        elif f"activity_{name}" in activity_masks:
            group_defs[name] = np.asarray(activity_masks[f"activity_{name}"], dtype=np.bool_)
    const_arr = np.asarray(constant_mask, dtype=np.bool_)
    group_defs["constant_train27"] = const_arr
    group_defs["nonconstant_train27"] = np.asarray(~const_arr, dtype=np.bool_)
    masked_groups = p01_metrics.masked_group_metrics(pred, gold, group_defs)

    # 平衡活跃度 MAE（四活跃度组 MAE 等权平均，仅在已有对应非空组时）
    balanced = p01_metrics.balanced_activity_mae(masked_groups)

    # 冻结真实源图非自环邻居覆盖分组
    cov_arr = np.asarray(coverage_mask, dtype=np.bool_)
    coverage_groups = p01_metrics.masked_group_metrics(
        pred,
        gold,
        {
            "covered_nonself_neighbor": cov_arr,
            "uncovered_no_nonself_neighbor": np.asarray(~cov_arr, dtype=np.bool_),
        },
    )

    # 上下文均值与汇总（r0=1个上下文, region=7个, r1=14个）
    ctx_arr = np.asarray(node_contexts, dtype=np.int64)
    unique_ctxs = sorted(set(int(v) for v in ctx_arr.tolist()))
    per_context: Dict[str, Any] = {}
    ctx_maes: List[float] = []
    ctx_mses: List[float] = []
    for ctx_id in unique_ctxs:
        mask = ctx_arr == ctx_id
        rec = p01_metrics.error_metrics(pred[:, mask, :], gold[:, mask, :])
        per_context[str(ctx_id)] = {
            "nodes": int(mask.sum()),
            "MSE": float(rec["MSE"]),
            "MAE": float(rec["MAE"]),
            "elements": int(rec["elements"]),
        }
        ctx_mses.append(float(rec["MSE"]))
        ctx_maes.append(float(rec["MAE"]))

    # 负预测比例与非负截断诊断
    negative_fraction = float(np.mean(pred < 0.0))
    clipped = np.clip(pred, 0.0, None)
    clipped_metrics = p01_metrics.error_metrics(clipped, gold)

    result: Dict[str, Any] = {
        "overall": {"MSE": float(overall["MSE"]), "MAE": float(overall["MAE"]), "elements": int(overall["elements"])},
        "windows": per_window,
        "horizons": per_horizon,
        "activity_groups": masked_groups,
        "balanced_activity_mae": balanced,
        "coverage_groups": coverage_groups,
        "contexts": {
            "count": len(unique_ctxs),
            "per_context": per_context,
            "MAE_summary": protocol.summary_statistics(ctx_maes),
            "MSE_summary": protocol.summary_statistics(ctx_mses),
        },
        "diagnostics": {
            "negative_prediction_fraction": negative_fraction,
            "clipped_nonnegative": {
                "MSE": float(clipped_metrics["MSE"]),
                "MAE": float(clipped_metrics["MAE"]),
                "elements": int(clipped_metrics["elements"]),
            },
        },
    }

    if baselines:
        comparisons: Dict[str, Any] = {}
        for base_name, base_pred in baselines.items():
            base_arr = np.asarray(base_pred, dtype=np.float64)
            base_overall = p01_metrics.error_metrics(base_arr, gold)
            base_cov = p01_metrics.masked_group_metrics(
                base_arr,
                gold,
                {
                    "covered_nonself_neighbor": cov_arr,
                    "uncovered_no_nonself_neighbor": np.asarray(~cov_arr, dtype=np.bool_),
                },
            )
            mse_diff = float(overall["MSE"]) - float(base_overall["MSE"])
            mae_diff = float(overall["MAE"]) - float(base_overall["MAE"])
            comparisons[base_name] = {
                "baseline_overall": {
                    "MSE": float(base_overall["MSE"]),
                    "MAE": float(base_overall["MAE"]),
                },
                "baseline_coverage_groups": base_cov,
                "model_minus_baseline": {
                    "MSE": mse_diff,
                    "MAE": mae_diff,
                },
                "relative_improvement_over_baseline": {
                    "MSE": None if float(base_overall["MSE"]) == 0.0 else float((float(base_overall["MSE"]) - float(overall["MSE"])) / float(base_overall["MSE"])),
                    "MAE": None if float(base_overall["MAE"]) == 0.0 else float((float(base_overall["MAE"]) - float(overall["MAE"])) / float(base_overall["MAE"])),
                },
            }
        result["baseline_comparisons"] = comparisons

    return result


def load_run_evidence(run_dir: Path) -> Dict[str, Any]:
    """离线加载单个运行/报告目录的所有已保存审计与数值证据。"""
    resources.check_stage_budget()
    directory = Path(run_dir)
    if not directory.is_dir():
        raise CheckError(f"run directory does not exist: {directory}")
    config_doc = artifacts.read_json(directory / "config.json")
    status_doc = artifacts.read_json(directory / "status.json")
    provenance = artifacts.read_json(directory / "provenance.json")
    metrics_doc = _read_optional_json(directory / "metrics.json") or {}
    history_doc = _read_optional_json(directory / "history.json")
    scores_doc = _read_optional_json(directory / "scores.json")
    baselines_doc = _read_optional_json(directory / "baselines.json")
    fit_diag = _read_optional_json(directory / "fit-diagnostics.json")
    graph_identity = _read_optional_json(directory / protocol.GRAPH_IDENTITY_FILE)
    billing_doc = _read_optional_json(directory / "billing.json")
    timing_doc = _read_optional_json(directory / "epoch-timing.json")
    plan_doc = _read_optional_json(directory / "plan.json")

    # 同步 epoch-timing sidecar 精确轮耗时
    if isinstance(history_doc, dict) and isinstance(timing_doc, dict):
        durations = timing_doc.get("epochs") or {}
        for rec in history_doc.get("epochs") or []:
            ep = str(rec.get("epoch"))
            if ep in durations:
                rec["wall_seconds"] = durations[ep]

    arrays_path = directory / "arrays.npz"
    arrays_data: Dict[str, np.ndarray] = {}
    if arrays_path.is_file():
        with np.load(arrays_path, allow_pickle=False) as loaded:
            for key in loaded.files:
                arrays_data[key] = np.asarray(loaded[key])

    cov_path = directory / protocol.COVERAGE_MASK_FILE
    coverage_mask = (
        np.asarray(np.load(cov_path, allow_pickle=False), dtype=np.bool_)
        if cov_path.is_file()
        else None
    )

    cfg_payload = config_doc.get("config") or {}
    from . import plan as ev_plan

    plan_binding = ev_plan.verify_plan_binding(directory)
    tier = plan_binding["tier"] if plan_binding is not None else None
    allowed_lrs = (
        plan_binding["plan"].learning_rates if plan_binding is not None else None
    )
    fit_config: Optional[protocol.FitConfig] = None
    if cfg_payload:
        fit_config = protocol.FitConfig.from_payload(
            cfg_payload,
            tier=tier,
            allowed_learning_rates=allowed_lrs,
            expected_graph_mode=cfg_payload.get("graph_mode"),
        )

    return {
        "run_id": config_doc.get("run_id") or directory.name,
        "run_dir": str(directory.resolve()),
        "operation": config_doc.get("operation"),
        "state": status_doc.get("state"),
        "dataset": config_doc.get("dataset"),
        "mode": config_doc.get("mode"),
        "purpose": config_doc.get("purpose"),
        "roles": dict(config_doc.get("roles") or {}),
        "protocol_controls": dict(config_doc.get("protocol_controls") or {}),
        "condition": dict(config_doc.get("condition") or {}),
        "config": fit_config,
        "config_doc": config_doc,
        "status_doc": status_doc,
        "provenance": provenance,
        "data_identity": provenance.get("data") or {},
        "graph_identity": graph_identity or (provenance.get("graph") or {}),
        "plan_doc": plan_doc,
        "plan_binding": plan_binding,
        "metrics": metrics_doc,
        "history": history_doc,
        "scores": scores_doc,
        "baselines": baselines_doc,
        "fit_diagnostics": fit_diag,
        "billing": billing_doc,
        "validation_metrics": metrics_doc.get("validation") or {},
        "validation_prediction": arrays_data.get("validation_prediction"),
        "validation_gold": arrays_data.get("validation_targets"),
        "arrays": arrays_data,
        "coverage_mask": coverage_mask,
    }


def _max_tree_diff(actual: Any, recorded: Any, prefix: str = "") -> List[Tuple[str, float]]:
    diffs: List[Tuple[str, float]] = []
    if isinstance(recorded, (int, float)) and not isinstance(recorded, bool):
        if not isinstance(actual, (int, float)) or isinstance(actual, bool):
            diffs.append((prefix, float("inf")))
        else:
            diffs.append((prefix, abs(float(actual) - float(recorded))))
    elif isinstance(recorded, dict) and isinstance(actual, dict):
        for key, rval in recorded.items():
            if key in actual:
                child = f"{prefix}.{key}" if prefix else str(key)
                diffs.extend(_max_tree_diff(actual[key], rval, child))
    return diffs


def write_exclusive_check_output(
    output_path: Path,
    payload: Mapping[str, Any],
    *,
    input_dirs: Sequence[Path] = (),
) -> str:
    """将检查结果写入单一、全新且绝不落在输入证据目录内的 JSON 文件。"""
    target = Path(output_path)
    if target.exists():
        raise CheckError(f"refusing to overwrite existing check output file: {target}")
    for input_dir in input_dirs:
        if artifacts.is_within(target, Path(input_dir)):
            raise CheckError(
                f"check output {target} must not be written inside input evidence directory {input_dir}"
            )
    artifacts.write_json_atomic(target, payload)
    return str(target.resolve())


def recompute_run(
    run_dir: Path,
    *,
    tolerance: float = protocol.RECOMPUTE_TOLERANCE,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """完全基于运行目录已保存产物重算并校验指标（不导入 torch，不读源 Parquet）。"""
    resources.check_stage_budget()
    ev = load_run_evidence(run_dir)
    arrays = ev["arrays"]
    metrics_doc = ev["metrics"]
    if not arrays:
        raise CheckError(f"{run_dir}: arrays.npz is missing; cannot recompute offline")
    if not metrics_doc:
        raise CheckError(f"{run_dir}: metrics.json is missing; cannot recompute offline")

    diffs: List[Tuple[str, float]] = []

    # 1. 验证集重算（fit/resume/report 均检查）
    if "validation_prediction" in arrays and "validation_targets" in arrays:
        val_rec = p01_metrics.error_metrics(
            np.asarray(arrays["validation_prediction"], dtype=np.float64),
            np.asarray(arrays["validation_targets"], dtype=np.float64),
        )
        saved_best_val = (metrics_doc.get("validation") or {}).get("best") or {}
        if saved_best_val:
            for k in ("MSE", "MAE"):
                if k in saved_best_val:
                    diffs.append((f"validation.best.{k}", abs(float(val_rec[k]) - float(saved_best_val[k]))))

    # 2. 若为 report 运行，用纯 NumPy 重算四窗口全量报告指标树
    operation = ev.get("operation")
    if operation == "report":
        report_json = _read_optional_json(Path(run_dir) / "report.json")
        if not isinstance(report_json, dict):
            raise CheckError(f"{run_dir}: report.json missing for report recompute")
        required_arrays = (
            "test_prediction",
            "test_targets",
            "node_contexts",
            *(f"activity_{name}" for name in p01.ACTIVITY_GROUP_NAMES),
            "constant_train27",
        )
        for req in required_arrays:
            if req not in arrays:
                raise CheckError(f"{run_dir}: report arrays.npz missing {req!r}")
        if ev["coverage_mask"] is None:
            raise CheckError(f"{run_dir}: missing saved {protocol.COVERAGE_MASK_FILE}")

        baselines_map: Dict[str, np.ndarray] = {}
        if "lastvalue_test_prediction" in arrays:
            baselines_map["LastValue"] = arrays["lastvalue_test_prediction"]
        if "sharedridge_test_prediction" in arrays:
            baselines_map["SharedRidge"] = arrays["sharedridge_test_prediction"]

        recomputed_test = compute_grouped_forecast_metrics(
            arrays["test_prediction"],
            arrays["test_targets"],
            starts=tuple(p01.MAIN_SPLIT.evaluation_starts),
            activity_masks={
                name: arrays[f"activity_{name}"]
                for name in p01.ACTIVITY_GROUP_NAMES
            },
            constant_mask=arrays["constant_train27"],
            coverage_mask=ev["coverage_mask"],
            node_contexts=arrays["node_contexts"],
            baselines=baselines_map or None,
        )
        saved_test = report_json.get("test_metrics") or metrics_doc.get("test") or {}
        diffs.extend(_max_tree_diff(recomputed_test, saved_test, "test_metrics"))

        # 验证三粒度/多种子集合聚合均值（若有 per_seed）
        per_seed = report_json.get("per_seed") or []
        if per_seed and "test_prediction_per_seed" in arrays:
            per_seed_preds = np.asarray(arrays["test_prediction_per_seed"], dtype=np.float64)
            targets = np.asarray(arrays["test_targets"], dtype=np.float64)
            seed_mses = []
            seed_maes = []
            for idx in range(per_seed_preds.shape[0]):
                rec = p01_metrics.error_metrics(per_seed_preds[idx], targets)
                seed_mses.append(float(rec["MSE"]))
                seed_maes.append(float(rec["MAE"]))
                if idx < len(per_seed):
                    saved_seed = per_seed[idx].get("test_overall") or {}
                    if "MSE" in saved_seed:
                        diffs.append((f"per_seed[{idx}].MSE", abs(float(rec["MSE"]) - float(saved_seed["MSE"]))))
                    if "MAE" in saved_seed:
                        diffs.append((f"per_seed[{idx}].MAE", abs(float(rec["MAE"]) - float(saved_seed["MAE"]))))
            mean_pred = per_seed_preds.mean(axis=0)
            diffs.append(("ensemble_mean_prediction_check", float(np.max(np.abs(mean_pred - arrays["test_prediction"])))))

    if not diffs:
        raise CheckError(f"{run_dir}: no verifiable metric fields were present to recompute")
    max_diff = max(val for _, val in diffs)
    worst = max(diffs, key=lambda item: item[1])
    passed = bool(math.isfinite(max_diff) and max_diff <= float(tolerance))
    result = {
        "operation": "recompute",
        "run_dir": str(Path(run_dir).resolve()),
        "run_id": ev["run_id"],
        "run_operation": operation,
        "saved_only": True,
        "source_parquet_touched": False,
        "tolerance": float(tolerance),
        "checked_fields": len(diffs),
        "max_abs_diff": float(max_diff),
        "worst_field": worst[0],
        "passed": passed,
    }
    if output_path is not None:
        result["output_path"] = write_exclusive_check_output(
            output_path, result, input_dirs=(Path(run_dir),)
        )
    return result


def _normalized_diff(left: float, right: float) -> float:
    return abs(float(left) - float(right)) / max(1.0, abs(float(left)), abs(float(right)))


def compare_runs(
    dir_a: Path,
    dir_b: Path,
    *,
    tolerance: float = protocol.REPETITION_TOLERANCE,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """比对同条件两次运行（例如同 seed 的 a 与 b）的一致性与可复现性误差。"""
    resources.check_stage_budget()
    ev_a = load_run_evidence(dir_a)
    ev_b = load_run_evidence(dir_b)
    reasons: List[str] = []

    if ev_a["state"] != "completed" or ev_b["state"] != "completed":
        reasons.append(f"both runs must be completed (got {ev_a['state']!r}, {ev_b['state']!r})")

    cond_a = ev_a["condition"].get("condition_id")
    cond_b = ev_b["condition"].get("condition_id")
    same_condition = bool(cond_a and cond_a == cond_b)
    if not same_condition:
        reasons.append(f"condition_id mismatch: {cond_a!r} != {cond_b!r}")

    for field in ("dataset", "mode"):
        if ev_a.get(field) != ev_b.get(field):
            reasons.append(f"{field} mismatch: {ev_a.get(field)!r} != {ev_b.get(field)!r}")

    if ev_a["config"].graph_mode != ev_b["config"].graph_mode or ev_a["config"].shuffle_seed != ev_b["config"].shuffle_seed:
        reasons.append("graph_mode or shuffle_seed mismatch")

    for field in ("source_edges_sha256", "exec_edges_sha256", "coverage_sha256"):
        if ev_a["graph_identity"].get(field) != ev_b["graph_identity"].get(field):
            reasons.append(f"graph.{field} mismatch")

    env_a = (ev_a["provenance"].get("environment") or {})
    env_b = (ev_b["provenance"].get("environment") or {})
    for field in ENVIRONMENT_COMPARE_FIELDS:
        if env_a.get(field) != env_b.get(field):
            reasons.append(f"environment.{field} mismatch: {env_a.get(field)!r} != {env_b.get(field)!r}")

    mae_a = ((ev_a["validation_metrics"] or {}).get("best") or {}).get("MAE")
    mae_b = ((ev_b["validation_metrics"] or {}).get("best") or {}).get("MAE")
    if mae_a is None or mae_b is None:
        reasons.append("missing best validation MAE in one or both runs")
        norm_mae_diff = float("inf")
    else:
        norm_mae_diff = _normalized_diff(float(mae_a), float(mae_b))
        if norm_mae_diff > float(tolerance):
            reasons.append(
                f"normalized validation MAE diff {norm_mae_diff:.6e} > {float(tolerance):.6e}"
            )

    pred_max_diff: Optional[float] = None
    pred_a = ev_a.get("validation_prediction")
    pred_b = ev_b.get("validation_prediction")
    if pred_a is not None and pred_b is not None and pred_a.shape == pred_b.shape:
        pred_max_diff = float(np.max(np.abs(np.asarray(pred_a, dtype=np.float64) - np.asarray(pred_b, dtype=np.float64))))

    passed = len(reasons) == 0
    result = {
        "operation": "compare",
        "run_a": {"run_id": ev_a["run_id"], "run_dir": ev_a["run_dir"], "validation_MAE": mae_a},
        "run_b": {"run_id": ev_b["run_id"], "run_dir": ev_b["run_dir"], "validation_MAE": mae_b},
        "same_condition": same_condition,
        "condition_id": cond_a if same_condition else None,
        "tolerance": float(tolerance),
        "max_normalized_validation_mae_diff": float(norm_mae_diff),
        "validation_prediction_max_abs_diff": pred_max_diff,
        "passed": passed,
        "reasons": reasons,
    }
    if output_path is not None:
        result["output_path"] = write_exclusive_check_output(
            output_path, result, input_dirs=(Path(dir_a), Path(dir_b))
        )
    return result


def summarize_shuffled_runs(
    run_dirs: Sequence[Path],
    *,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """脱机计算 ``shuffle_seed = 0, 1, 2`` 三个独立乱序对照的均值与标准差汇总。

    本函数仅读取三个运行/报告目录已持久化产物，严禁调用 ``torch`` 或源 Parquet 文件。
    """
    resources.check_stage_budget()
    if len(run_dirs) != len(protocol.SHUFFLE_SEEDS):
        raise CheckError(
            f"summarize-shuffled requires exactly {len(protocol.SHUFFLE_SEEDS)} directories "
            f"covering shuffle seeds {list(protocol.SHUFFLE_SEEDS)}, got {len(run_dirs)}"
        )

    records: List[Dict[str, Any]] = []
    seen_seeds: Dict[int, Dict[str, Any]] = {}
    exec_edge_hashes: set[str] = set()
    baseline_identities: Optional[Tuple[Any, ...]] = None

    for path in run_dirs:
        directory = Path(path)
        ev = load_run_evidence(directory)
        cfg = ev["config"]
        if cfg is None or cfg.graph_mode != "shuffled":
            raise CheckError(f"{directory}: expected graph_mode='shuffled'")
        if ev["state"] != "completed":
            raise CheckError(f"{directory}: run is not completed ({ev['state']!r})")
        s_seed = cfg.shuffle_seed
        if s_seed not in protocol.SHUFFLE_SEEDS:
            raise CheckError(f"{directory}: invalid shuffle_seed {s_seed!r}")
        if s_seed in seen_seeds:
            raise CheckError(f"duplicate shuffle_seed {s_seed} across input directories")

        graph_id = ev["graph_identity"]
        data_id = ev["data_identity"]
        tier_id = (ev.get("plan_binding") or {}).get("tier_id")
        if ev["operation"] == "report":
            op_identity: Tuple[Any, ...] = (
                float(cfg.learning_rate),
                tier_id,
            )
        else:
            op_identity = (
                int(cfg.seed),
                float(cfg.learning_rate),
                int(cfg.epochs),
                (ev.get("roles") or {}).get("repeat_role"),
                tier_id,
            )
        identity_key = (
            ev["dataset"],
            ev["mode"],
            cfg.model,
            data_id.get("source_sha256"),
            data_id.get("node_keys_sha256"),
            graph_id.get("source_edges_sha256"),
            graph_id.get("coverage_sha256"),
            (ev["provenance"].get("protocol") or {}).get("sha256"),
            ev["operation"],
            op_identity,
        )
        if baseline_identities is None:
            baseline_identities = identity_key
        elif identity_key != baseline_identities:
            raise CheckError(
                f"{directory}: shuffled run identity/seed/operation differs from sibling shuffled runs"
            )

        exec_hash = str(graph_id.get("exec_edges_sha256") or "")
        if not exec_hash or exec_hash == str(graph_id.get("source_edges_sha256")):
            raise CheckError(f"{directory}: invalid or unchanged shuffled exec_edges_sha256")
        exec_edge_hashes.add(exec_hash)

        val_best = ((ev["validation_metrics"] or {}).get("best")) or {}
        entry: Dict[str, Any] = {
            "shuffle_seed": int(s_seed),
            "model_seed": None if ev["operation"] == "report" else int(cfg.seed),
            "run_id": ev["run_id"],
            "run_dir": ev["run_dir"],
            "operation": ev["operation"],
            "exec_edges_sha256": exec_hash,
            "validation_MSE": val_best.get("MSE"),
            "validation_MAE": val_best.get("MAE"),
        }
        if ev["operation"] == "report":
            rep_json = artifacts.read_json(directory / "report.json")
            t_metrics = rep_json.get("test_metrics") or {}
            entry["test_metrics"] = t_metrics
            entry["per_seed"] = rep_json.get("per_seed") or []
        records.append(entry)
        seen_seeds[int(s_seed)] = entry

    if set(seen_seeds.keys()) != set(protocol.SHUFFLE_SEEDS):
        raise CheckError(
            f"missing required shuffle seeds {list(protocol.SHUFFLE_SEEDS)}; got {sorted(seen_seeds.keys())}"
        )
    if len(exec_edge_hashes) != len(protocol.SHUFFLE_SEEDS):
        raise CheckError("shuffled runs do not have three distinct exec_edges_sha256 graphs")

    ordered = [seen_seeds[s] for s in protocol.SHUFFLE_SEEDS]
    val_mses = [float(item["validation_MSE"]) for item in ordered if item.get("validation_MSE") is not None]
    val_maes = [float(item["validation_MAE"]) for item in ordered if item.get("validation_MAE") is not None]

    summary: Dict[str, Any] = {
        "operation": "summarize-shuffled",
        "saved_only": True,
        "source_parquet_touched": False,
        "dataset": baseline_identities[0],
        "mode": baseline_identities[1],
        "model": baseline_identities[2],
        "graph_mode": "shuffled",
        "shuffle_seeds": list(protocol.SHUFFLE_SEEDS),
        "entry_operation": baseline_identities[8],
        "model_seed": None if baseline_identities[8] == "report" else baseline_identities[9][0],
        "validation_MSE_across_3_graphs": protocol.summary_statistics(val_mses),
        "validation_MAE_across_3_graphs": protocol.summary_statistics(val_maes),
        "per_shuffle_seed": [
            {
                "shuffle_seed": item["shuffle_seed"],
                "model_seed": item["model_seed"],
                "run_id": item["run_id"],
                "run_dir": item["run_dir"],
                "exec_edges_sha256": item["exec_edges_sha256"],
                "validation_MSE": item["validation_MSE"],
                "validation_MAE": item["validation_MAE"],
            }
            for item in ordered
        ],
    }

    if baseline_identities[8] == "report":
        test_mses = [float(item["test_metrics"]["overall"]["MSE"]) for item in ordered]
        test_maes = [float(item["test_metrics"]["overall"]["MAE"]) for item in ordered]
        cov_maes = [
            float(item["test_metrics"]["coverage_groups"]["covered_nonself_neighbor"]["MAE"])
            for item in ordered
        ]
        uncov_maes = [
            float(item["test_metrics"]["coverage_groups"]["uncovered_no_nonself_neighbor"]["MAE"])
            for item in ordered
        ]
        summary["test_overall_across_3_graphs"] = {
            "MSE": protocol.summary_statistics(test_mses),
            "MAE": protocol.summary_statistics(test_maes),
        }
        summary["test_coverage_MAE_across_3_graphs"] = {
            "covered_nonself_neighbor": protocol.summary_statistics(cov_maes),
            "uncovered_no_nonself_neighbor": protocol.summary_statistics(uncov_maes),
        }
        # 同模型 seed 分别跨 3 张打乱图平均
        per_model_seed_map: Dict[int, List[Tuple[float, float]]] = {}
        for item in ordered:
            for s_rec in item.get("per_seed") or []:
                m_seed = int(s_rec["seed"])
                per_model_seed_map.setdefault(m_seed, []).append(
                    (float(s_rec["test_overall"]["MSE"]), float(s_rec["test_overall"]["MAE"]))
                )
        if per_model_seed_map:
            summary["per_model_seed_across_3_graphs"] = {
                str(m_seed): {
                    "MSE": protocol.summary_statistics([p[0] for p in pairs]),
                    "MAE": protocol.summary_statistics([p[1] for p in pairs]),
                }
                for m_seed, pairs in sorted(per_model_seed_map.items())
            }
        # 若存在 LastValue/SharedRidge 比较项，一并计算三图均差
        first_comps = ordered[0]["test_metrics"].get("baseline_comparisons") or {}
        comp_summary: Dict[str, Any] = {}
        for base_name in first_comps:
            mse_diffs = [
                float(item["test_metrics"]["baseline_comparisons"][base_name]["model_minus_baseline"]["MSE"])
                for item in ordered
            ]
            mae_diffs = [
                float(item["test_metrics"]["baseline_comparisons"][base_name]["model_minus_baseline"]["MAE"])
                for item in ordered
            ]
            comp_summary[base_name] = {
                "model_minus_baseline_MSE": protocol.summary_statistics(mse_diffs),
                "model_minus_baseline_MAE": protocol.summary_statistics(mae_diffs),
            }
        if comp_summary:
            summary["test_baseline_comparisons_across_3_graphs"] = comp_summary

    if output_path is not None:
        summary["output_path"] = write_exclusive_check_output(
            output_path, summary, input_dirs=[Path(p) for p in run_dirs]
        )
    return summary
