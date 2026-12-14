"""门控解锁的四窗口滚动测试报告生成器（``2023-07`` 至 ``2023-12``）。

严格设计规则：
1. 必须先经 ``diagnostics.diagnose_block`` 验证全部 ``a`` 阶段门控与全部 3 对 ``a/b`` 重复门
   （``learning_ready == True``）才可解锁；未达标则拒绝触碰测试窗口或输出报告；
2. 仅在本阶段构建四窗口滚动测试数组（``starts = 24, 25, 26, 27``），恢复已验证 3 种子最佳
   检查点并在每个窗口遍历起点重设 ``W=None`` 执行推理；
3. 同时输出冻结源图覆盖分组（``covered_nonself_neighbor`` vs
   ``uncovered_no_nonself_neighbor``）、训练期活跃度分层与平衡 MAE、分窗口、分步长、上下文、
   负预测比例与非负截断诊断，以及相对 ``LastValue`` 与冻结 ``SharedRidge`` 的差值；
4. 将全部计算所需的测试预测、目标、基线与掩码矩阵自包含写入 ``arrays.npz`` 及 ``report.json``，
   确保事后脱机 ``recompute`` 无需 PyTorch 或源 Parquet 文件即可逐比特复核。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import numpy as np

from . import artifacts, checkpoints, checks, diagnostics, protocol, resources
from . import data as ev_data
from . import graph as ev_graph
from . import model as ev_model
from . import plan as ev_plan


class ReportError(protocol.ProtocolError):
    """当报告未通过前置门控或跨条件/跨账本拼接证据时抛出。"""


def build_test_report(
    *,
    selection_path: Path,
    a_dirs: Mapping[int, Path],
    b_dirs: Mapping[int, Path],
    output_dir: Path,
    demand_path: Optional[Path] = None,
    graph_path: Optional[Path] = None,
    require_published_shape: Optional[bool] = None,
    ledger_path: Optional[Path] = None,
    batch_id: Optional[str] = None,
    allow_dev: bool = False,
    command_args: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    resources.check_stage_budget()
    diag = diagnostics.diagnose_block(
        selection_path=Path(selection_path),
        a_dirs=a_dirs,
        b_dirs=b_dirs,
        ledger_path=ledger_path,
        batch_id=batch_id,
    )
    if not diag.get("learning_ready"):
        raise ReportError(
            "report refused: learning_ready is False; all a-stage gates and a/b reproducibility must pass first"
        )

    selection = artifacts.read_json(Path(selection_path))
    dataset = str(selection["dataset"])
    mode = str(selection["mode"])
    graph_mode = str(selection["graph_mode"])
    shuffle_seed = selection.get("shuffle_seed")

    # 校验所有 a 组目录并在同一配置下加载需求数据与图边集
    a_evidence = {int(seed): checks.load_run_evidence(Path(path)) for seed, path in a_dirs.items()}
    sample_ev = a_evidence[protocol.SEEDS[0]]
    purpose = str(sample_ev.get("purpose") or "protocol")
    plan_binding = sample_ev.get("plan_binding")
    if plan_binding is None:
        raise ReportError("report requires plan-bound a-stage evidence")
    resolved_plan = plan_binding["plan"]
    tier = resolved_plan.tier(str(selection["tier_id"]))

    demand_adapter = ev_data.load_demand_data(
        dataset,
        mode=mode,
        demand_path=demand_path,
        require_published_shape=require_published_shape,
    )
    source_graph = ev_graph.load_source_graph(
        demand_adapter,
        graph_path=graph_path,
        require_published_shape=require_published_shape,
    )
    exec_graph = ev_graph.resolve_execution_graph(
        source_graph, graph_mode=graph_mode, shuffle_seed=shuffle_seed
    )

    if demand_adapter.demand.source_sha256 != selection.get("data_sha256") or demand_adapter.keys_sha256 != selection.get("keys_sha256"):
        raise ReportError("demand data identity does not match frozen selection")
    if exec_graph.source_edges_sha256 != selection.get("source_edges_sha256") or exec_graph.exec_edges_sha256 != selection.get("exec_edges_sha256"):
        raise ReportError("graph identity does not match frozen selection")

    # 仅在通过全部门控的此刻构建四窗口测试数组与基线
    fit_arrays = demand_adapter.fit_arrays()
    report_arrays = demand_adapter.report_arrays()
    ridge_ref = ev_data.fit_shared_ridge_reference(demand_adapter)
    baseline_preds = ev_data.evaluate_report_baselines(
        demand_adapter, report_arrays, ridge_ref
    )
    masks = demand_adapter.training_masks()

    # 恢复 3 个 a 种子的最佳检查点并逐个预测（验证集与四窗口测试集）
    per_seed_records: List[Dict[str, Any]] = []
    seed_test_preds: List[np.ndarray] = []
    seed_val_preds: List[np.ndarray] = []
    edge_index_np = exec_graph.edge_index_array()

    for seed in protocol.SEEDS:
        ev = a_evidence[seed]
        run_dir = Path(ev["run_dir"])
        best_ckpt = checkpoints.load_best(run_dir / protocol.RUN_DIRECTORY_FILES["best_weights"])
        fit_cfg = ev["config"]
        model = ev_model.build_model(demand_adapter.node_count, fit_cfg)
        device = ev_model.resolve_device(fit_cfg.device)
        model.load_state_dict(
            {
                name: tensor.to(device=device, dtype=model.linear.weight.dtype)
                for name, tensor in best_ckpt["model_state"].items()
            }
        )
        scale = float(best_ckpt["scale"])

        # 复核验证集预测并推理四窗口测试集（每次均以 W=None 开始遍历）
        val_pred, _ = ev_model.predict_sequence(
            model, fit_arrays.validation_inputs, edge_index_np, scale, fit_cfg.device
        )
        test_pred, test_relu_zero = ev_model.predict_sequence(
            model, report_arrays.test_inputs, edge_index_np, scale, fit_cfg.device
        )
        seed_val_preds.append(val_pred)
        seed_test_preds.append(test_pred)

        seed_metrics = checks.compute_grouped_forecast_metrics(
            test_pred,
            report_arrays.test_targets,
            starts=report_arrays.starts,
            activity_masks=masks,
            constant_mask=masks["constant_train27"],
            coverage_mask=exec_graph.has_nonself_neighbor,
            node_contexts=demand_adapter.node_keys[:, 0],
            baselines=baseline_preds,
        )
        per_seed_records.append(
            {
                "seed": seed,
                "run_id": ev["run_id"],
                "run_dir": ev["run_dir"],
                "selected_epoch": int((best_ckpt["manifest"] or {})["epoch"]),
                "validation_best": dict((best_ckpt["manifest"] or {})["validation"]),
                "test_overall": dict(seed_metrics["overall"]),
                "test_coverage_groups": dict(seed_metrics["coverage_groups"]),
                "test_balanced_activity_mae": seed_metrics["balanced_activity_mae"],
                "test_relu_zero_fraction": float(test_relu_zero),
            }
        )

    # 三种子集成平均预测及其完整分面指标（同时记录三颗种子的离散统计）
    ensemble_test_pred = np.mean(np.stack(seed_test_preds, axis=0), axis=0)
    ensemble_val_pred = np.mean(np.stack(seed_val_preds, axis=0), axis=0)
    ensemble_test_metrics = checks.compute_grouped_forecast_metrics(
        ensemble_test_pred,
        report_arrays.test_targets,
        starts=report_arrays.starts,
        activity_masks=masks,
        constant_mask=masks["constant_train27"],
        coverage_mask=exec_graph.has_nonself_neighbor,
        node_contexts=demand_adapter.node_keys[:, 0],
        baselines=baseline_preds,
    )
    seed_test_mses = [float(item["test_overall"]["MSE"]) for item in per_seed_records]
    seed_test_maes = [float(item["test_overall"]["MAE"]) for item in per_seed_records]

    # 预留 report 运行目录并持久化自包含报告与脱机重算数组
    out_target = Path(output_dir)
    report_run_dir = artifacts.reserve_run(
        out_target.name,
        purpose=purpose,
        operation="report",
        output_root=out_target.parent,
    )
    graph_identity_payload = ev_graph.save_graph_artifacts(report_run_dir, exec_graph)

    val_ensemble_metrics = checks.p01_metrics.error_metrics(
        ensemble_val_pred, fit_arrays.validation_targets
    )
    metrics_payload = {
        "scientific_version": resolved_plan.scientific_version,
        "artifact_format_version": protocol.ARTIFACT_FORMAT_VERSION,
        "report_version": protocol.REPORT_VERSION,
        "dataset": dataset,
        "mode": mode,
        "graph_mode": graph_mode,
        "shuffle_seed": shuffle_seed,
        "validation": {
            "best": {
                "MSE": float(val_ensemble_metrics["MSE"]),
                "MAE": float(val_ensemble_metrics["MAE"]),
                "elements": int(val_ensemble_metrics["elements"]),
            }
        },
        "test": ensemble_test_metrics,
        "shared_ridge_validation": ridge_ref["validation"],
        "shared_ridge_selected_lambda": ridge_ref["selected_lambda"],
    }
    report_payload = {
        "scientific_version": resolved_plan.scientific_version,
        "artifact_format_version": protocol.ARTIFACT_FORMAT_VERSION,
        "report_version": protocol.REPORT_VERSION,
        "test_labels_used": True,
        "dataset": dataset,
        "mode": mode,
        "model": resolved_plan.model,
        "graph_mode": graph_mode,
        "shuffle_seed": shuffle_seed,
        "split": protocol.split_payload(),
        "plan": ev_plan.plan_block(resolved_plan, tier),
        "selection_sha256": selection.get("selection_sha256"),
        "diagnostics": diag,
        "coverage_definition": exec_graph.source_graph.coverage_metadata(),
        "test_metrics": ensemble_test_metrics,
        "per_seed": per_seed_records,
        "per_seed_test_summary": {
            "MSE": protocol.summary_statistics(seed_test_mses),
            "MAE": protocol.summary_statistics(seed_test_maes),
        },
        "shared_ridge_selected_lambda": ridge_ref["selected_lambda"],
    }

    np.savez(
        report_run_dir.path / "arrays.npz",
        validation_prediction=np.ascontiguousarray(ensemble_val_pred, dtype=np.float64),
        validation_targets=np.ascontiguousarray(fit_arrays.validation_targets, dtype=np.float64),
        test_prediction=np.ascontiguousarray(ensemble_test_pred, dtype=np.float64),
        test_prediction_per_seed=np.ascontiguousarray(np.stack(seed_test_preds, axis=0), dtype=np.float64),
        test_targets=np.ascontiguousarray(report_arrays.test_targets, dtype=np.float64),
        lastvalue_test_prediction=np.ascontiguousarray(baseline_preds["LastValue"], dtype=np.float64),
        sharedridge_test_prediction=np.ascontiguousarray(baseline_preds["SharedRidge"], dtype=np.float64),
        node_contexts=np.ascontiguousarray(demand_adapter.node_keys[:, 0], dtype=np.int64),
        activity_inactive=np.ascontiguousarray(masks["activity_inactive"], dtype=np.bool_),
        activity_low=np.ascontiguousarray(masks["activity_low"], dtype=np.bool_),
        activity_medium=np.ascontiguousarray(masks["activity_medium"], dtype=np.bool_),
        activity_high=np.ascontiguousarray(masks["activity_high"], dtype=np.bool_),
        constant_train27=np.ascontiguousarray(masks["constant_train27"], dtype=np.bool_),
    )

    plan_binding_block = ev_plan.plan_block(resolved_plan, tier)
    artifacts.write_json(report_run_dir, "plan.json", ev_plan.snapshot_document(resolved_plan, tier))
    artifacts.write_json(report_run_dir, "metrics.json", metrics_payload)
    artifacts.write_json(report_run_dir, "report.json", report_payload)

    config_payload = {
        "artifact_format_version": protocol.ARTIFACT_FORMAT_VERSION,
        "scientific_version": resolved_plan.scientific_version,
        "run_id": report_run_dir.run_id,
        "operation": "report",
        "dataset": dataset,
        "mode": mode,
        "purpose": purpose,
        "plan": plan_binding_block,
        "config": sample_ev["config"].to_payload(),
        "roles": {"report_seeds": list(protocol.SEEDS)},
        "protocol_controls": {"complete": True, "deviations": []},
        "condition": dict(sample_ev["condition"]),
    }
    artifacts.write_json(report_run_dir, "config.json", config_payload)
    env_payload = artifacts.capture_environment(sample_ev["config"].device)
    src_payload = artifacts.capture_source(report_run_dir)
    provenance_payload = artifacts.provenance_payload(
        purpose=purpose,
        operation="report",
        config=sample_ev["config"].to_payload(),
        roles={"report_seeds": list(protocol.SEEDS)},
        data_identity=demand_adapter.provenance(),
        source_record=src_payload,
        environment=env_payload,
        plan=plan_binding_block,
        extra={
            "run_id": report_run_dir.run_id,
            "graph": graph_identity_payload,
            "selection_sha256": selection.get("selection_sha256"),
        },
    )
    artifacts.write_json(report_run_dir, "provenance.json", provenance_payload)
    if command_args is not None:
        artifacts.write_command(
            report_run_dir,
            command_args if isinstance(command_args, (list, tuple)) else [str(command_args)],
        )
    artifacts.set_status(
        report_run_dir,
        "completed",
        run_id=report_run_dir.run_id,
        operation="report",
        message="four-window test report completed",
    )

    recompute_check = checks.recompute_run(report_run_dir.path)
    if not recompute_check["passed"]:
        raise ReportError(
            f"post-report offline recompute verification failed: max_abs_diff={recompute_check['max_abs_diff']}"
        )

    return {
        "operation": "report",
        "run_id": report_run_dir.run_id,
        "run_dir": str(report_run_dir.path.resolve()),
        "dataset": dataset,
        "mode": mode,
        "graph_mode": graph_mode,
        "shuffle_seed": shuffle_seed,
        "tier_id": tier.id,
        "test_overall": ensemble_test_metrics["overall"],
        "recompute": recompute_check,
        "report": report_payload,
    }
