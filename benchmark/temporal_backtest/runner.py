"""P02-T013 分阶段运行控制器：preflight、cost-sample、fit/resume、select 与 lock。

严格设计边界：
1. 本模块所有阶段（``preflight``、``cost-sample``、``fit``、``resume``、``select``、``lock``）
   仅使用 :func:`data.load_fold_fit_bundle`，物理上绝不解码当折 ``eval`` 目标月或主测试期 ``2023-07..12``；
2. 必须先完成两折 6 块选模、44 条有限拟合与全部 18 对验证集 ``a/b`` 重复检验，
   方能冻结写入不可变的 ``lock.json``；
3. 学习有效性及末段诊断（``learning_ready``）完整记录在 ``lock.json`` 与报告中，但**非阻断**。
"""

from __future__ import annotations

import json
import math
import statistics
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from benchmark.nograph_baseline import metrics as p01_metrics

from . import baselines, engine, ledger, matrix, protocol
from . import data as t013_data


def _read_json(path: Path) -> Any:
    target = Path(path)
    if not target.is_file():
        raise protocol.T013Error(f"missing required artifact: {target}")
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise protocol.T013Error(f"{target}: unreadable JSON: {exc}") from exc


def _read_optional_json(path: Path) -> Any:
    target = Path(path)
    if not target.is_file():
        return None
    return _read_json(target)


def trajectory_dir(output_dir: Path, trajectory_id: str) -> Path:
    return Path(output_dir) / "trajectories" / str(trajectory_id)


def selection_file(output_dir: Path, block: matrix.BlockSpec) -> Path:
    return Path(output_dir) / "selections" / f"{block.slug}.json"


def _load_recovery_payload(recovery_path: Path) -> engine.RestoreState:
    target = Path(recovery_path)
    if target.is_dir():
        target = target / protocol.TRAJECTORY_FILES["last_recovery"]
    protocol.reject_main_split_artifact(target, label="recovery_checkpoint")
    if not target.is_file():
        raise protocol.T013Error(f"missing recovery checkpoint: {target}")
    try:
        raw = torch.load(target, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise protocol.T013Error(f"cannot load recovery checkpoint {target}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise protocol.T013Error(f"recovery checkpoint {target} is not a mapping")
    protocol.reject_main_split_artifact(raw, label=f"recovery ({target})")
    if "scientific_identity" not in raw or "completed_epoch" not in raw:
        raise protocol.T013Error(
            f"recovery checkpoint {target} lacks T013 scientific_identity/completed_epoch"
        )
    return engine.RestoreState(
        scientific_identity=dict(raw["scientific_identity"]),
        completed_epoch=int(raw["completed_epoch"]),
        updates=int(raw["updates"]),
        model_state=dict(raw["model_state"]),
        optimizer_state=dict(raw["optimizer_state"]),
        history=list(raw["history"]),
        scores=dict(raw["scores"]),
        update_records=list(raw["update_records"]),
        best=dict(raw["best"]),
        random_states=dict(raw["random_states"]),
        init_digest=str(raw["init_digest"]),
        init_state=dict(raw["init_state"]),
        best_validation_topk=raw.get("best_validation_topk"),
    )


def _save_epoch_snapshot(traj_dir: Path, traj_runner: engine.TrajectoryRunner) -> None:
    """每个完整轮次结束时原子落盘恢复断点、history 与逐轮耗时。"""
    traj_dir.mkdir(parents=True, exist_ok=True)
    recovery_path = traj_dir / protocol.TRAJECTORY_FILES["last_recovery"]
    recovery_payload = traj_runner.build_recovery_payload()
    # 使用临时文件 + fsync + os.replace 原子写入 torch checkpoint
    import io

    buf = io.BytesIO()
    torch.save(recovery_payload, buf)
    protocol.write_bytes_atomic(recovery_path, buf.getvalue())
    protocol.write_json_atomic(
        traj_dir / protocol.TRAJECTORY_FILES["history"],
        {"trajectory_id": traj_runner.spec.trajectory_id, "epochs": traj_runner.history},
    )
    protocol.write_json_atomic(
        traj_dir / protocol.TRAJECTORY_FILES["timing"],
        {
            "trajectory_id": traj_runner.spec.trajectory_id,
            "device": traj_runner.config.device,
            "completed_epoch": int(traj_runner.completed_epoch),
            "full_rounds": {
                str(r["epoch"]): {
                    "seconds": float(r["wall_seconds"]),
                    "device": str(r.get("device", traj_runner.config.device)),
                }
                for r in traj_runner.history
            },
        },
    )
    protocol.write_json_atomic(
        traj_dir / protocol.TRAJECTORY_FILES["status"],
        {
            "scientific_version": protocol.SCIENTIFIC_VERSION,
            "trajectory_id": traj_runner.spec.trajectory_id,
            "state": "sampled"
            if traj_runner.completed_epoch < traj_runner.spec.epochs
            else "finalizing",
            "completed_epoch": int(traj_runner.completed_epoch),
            "target_epochs": int(traj_runner.spec.epochs),
            "updates": int(traj_runner.updates),
            "updated": protocol.utc_now(),
        },
    )


def _persist_fit_result(
    output_dir: Path,
    config: protocol.BacktestConfig,
    bundle: t013_data.FoldFitBundle,
    result: engine.FitResult,
    *,
    execution_id: str,
    ledger_id: str,
    elapsed_seconds: float,
    val_baselines: Mapping[str, Any],
) -> Dict[str, Any]:
    """将采样停点或完整拟合轨迹的结果原子持久化到轨迹目录。"""
    import io

    traj_dir = trajectory_dir(output_dir, result.spec.trajectory_id)
    traj_dir.mkdir(parents=True, exist_ok=True)

    protocol.write_json_atomic(
        traj_dir / protocol.TRAJECTORY_FILES["config"],
        {
            "scientific_version": protocol.SCIENTIFIC_VERSION,
            "evidence_role": protocol.EVIDENCE_ROLE,
            "trajectory_id": result.spec.trajectory_id,
            "fold": result.spec.fold,
            "model": result.spec.model,
            "model_seed": int(result.spec.model_seed),
            "repeat_role": result.spec.repeat_role,
            "stage_role": result.spec.stage_role,
            "learning_rate": float(result.learning_rate),
            "epochs": int(result.spec.epochs),
            "device": str(config.device),
            "eval_split_name": protocol.EVAL_SPLIT_NAME,
            "config_snapshot": config.science_snapshot(),
        },
    )
    protocol.write_json_atomic(
        traj_dir / protocol.TRAJECTORY_FILES["matrix"],
        {**result.spec.payload(), "learning_rate": float(result.learning_rate)},
    )
    protocol.write_json_atomic(
        traj_dir / protocol.TRAJECTORY_FILES["identity"],
        {
            **result.scientific_identity,
            "trajectory_id": result.spec.trajectory_id,
            "stage_role": result.spec.stage_role,
            "repeat_role": result.spec.repeat_role,
            "data_identity": bundle.identity_payload(),
        },
    )
    protocol.write_json_atomic(
        traj_dir / protocol.TRAJECTORY_FILES["init_digest"],
        {
            "trajectory_id": result.spec.trajectory_id,
            "fold": result.spec.fold,
            "model": result.spec.model,
            "model_seed": int(result.spec.model_seed),
            "sha256": result.init_digest,
            "parameter_count": int(result.parameter_count),
        },
    )
    protocol.write_json_atomic(
        traj_dir / protocol.TRAJECTORY_FILES["preprocessing"],
        bundle.rms_info,
    )
    protocol.write_json_atomic(
        traj_dir / protocol.TRAJECTORY_FILES["baselines"],
        {
            "fold": bundle.fold,
            "split": "validation",
            "eval_labels_used": False,
            "scores": val_baselines["scores"],
            "naive_ref": val_baselines["naive_ref"],
            "shared_ridge_selected_lambda": val_baselines["shared_ridge_selected_lambda"],
        },
    )
    protocol.write_json_atomic(
        traj_dir / protocol.TRAJECTORY_FILES["history"],
        {"trajectory_id": result.spec.trajectory_id, "epochs": result.history},
    )
    protocol.write_json_atomic(
        traj_dir / protocol.TRAJECTORY_FILES["gradients"],
        {"trajectory_id": result.spec.trajectory_id, "updates": result.update_records},
    )
    protocol.write_json_atomic(
        traj_dir / protocol.TRAJECTORY_FILES["scores"],
        result.scores,
    )
    protocol.write_json_atomic(
        traj_dir / protocol.TRAJECTORY_FILES["fit_diagnostics"],
        result.fit_diagnostics,
    )

    metrics_payload = {
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "evidence_role": protocol.EVIDENCE_ROLE,
        "trajectory_id": result.spec.trajectory_id,
        "fold": result.spec.fold,
        "model": result.spec.model,
        "model_seed": int(result.spec.model_seed),
        "repeat_role": result.spec.repeat_role,
        "learning_rate": float(result.learning_rate),
        "parameter_count": int(result.parameter_count),
        "best": result.best,
        "validation": {"best": result.validation_metrics},
        "eval_labels_used": False,
    }
    protocol.write_json_atomic(
        traj_dir / protocol.TRAJECTORY_FILES["metrics"], metrics_payload
    )

    # 保存 weights/best.pt
    weights_payload = {
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "trajectory_id": result.spec.trajectory_id,
        "scientific_identity": result.scientific_identity,
        "best_epoch": int(result.best["epoch"]),
        "updates": int(result.best["updates"]),
        "learning_rate": float(result.learning_rate),
        "scale": float(result.scale),
        "parameter_count": int(result.parameter_count),
        "model_state": result.best_model_state,
        "validation": result.validation_metrics,
    }
    w_buf = io.BytesIO()
    torch.save(weights_payload, w_buf)
    protocol.write_bytes_atomic(traj_dir / protocol.TRAJECTORY_FILES["best_weights"], w_buf.getvalue())

    # 保存 validation 数组（仅 validation，不含 eval）
    arr_buf = io.BytesIO()
    np.savez(
        arr_buf,
        validation_prediction=np.ascontiguousarray(result.best_validation_prediction, dtype=np.float64),
        validation_targets=np.ascontiguousarray(result.validation_targets, dtype=np.float64),
        node_keys=np.ascontiguousarray(bundle.node_keys, dtype=np.int64),
    )
    protocol.write_bytes_atomic(traj_dir / protocol.TRAJECTORY_FILES["arrays"], arr_buf.getvalue())

    protocol.write_json_atomic(
        traj_dir / protocol.TRAJECTORY_FILES["timing"],
        {
            "trajectory_id": result.spec.trajectory_id,
            "device": config.device,
            "completed_epoch": int(result.completed_epoch),
            "full_rounds": {
                str(r["epoch"]): {
                    "seconds": float(r["wall_seconds"]),
                    "device": str(r.get("device", config.device)),
                }
                for r in result.history
            },
        },
    )
    protocol.write_json_atomic(
        traj_dir / protocol.TRAJECTORY_FILES["billing"],
        {
            "trajectory_id": result.spec.trajectory_id,
            "execution_id": execution_id,
            "ledger_id": ledger_id,
            "execution_seconds": float(elapsed_seconds),
            "status": result.status,
            "recorded": protocol.utc_now(),
        },
    )
    status_doc = {
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "trajectory_id": result.spec.trajectory_id,
        "state": result.status,
        "completed_epoch": int(result.completed_epoch),
        "target_epochs": int(result.spec.epochs),
        "updates": int(result.updates),
        "best_epoch": int(result.best["epoch"]),
        "best_validation_MSE": float(result.validation_metrics["MSE"]),
        "best_validation_MAE": float(result.validation_metrics["MAE"]),
        "init_digest": result.init_digest,
        "history_sha256": protocol.sha256_file(traj_dir / protocol.TRAJECTORY_FILES["history"]),
        "best_weights_sha256": protocol.sha256_file(traj_dir / protocol.TRAJECTORY_FILES["best_weights"]),
        "arrays_sha256": protocol.sha256_file(traj_dir / protocol.TRAJECTORY_FILES["arrays"]),
        "validation_prediction_sha256": engine.array_sha256(result.best_validation_prediction),
        "updated": protocol.utc_now(),
    }
    protocol.write_json_atomic(traj_dir / protocol.TRAJECTORY_FILES["status"], status_doc)
    return status_doc


def _verify_p01_fit_identity(bundles: Mapping[str, t013_data.FoldFitBundle]) -> Dict[str, Any]:
    """在不解码 eval 月份的前提下，预检 r0 源数据与节点键摘要匹配 P01-T007。"""
    ref = protocol.P01_T007_R0_REFERENCE
    mismatches: List[str] = []
    for fold, bundle in bundles.items():
        if bundle.node_count != int(ref["nodes"]):
            mismatches.append(f"fold {fold}: nodes {bundle.node_count} != {ref['nodes']}")
        if bundle.source_sha256 != ref["source_sha256"]:
            mismatches.append(
                f"fold {fold}: source_sha256 {bundle.source_sha256!r} != {ref['source_sha256']!r}"
            )
        if bundle.node_keys_sha256 != ref["node_keys_sha256"]:
            mismatches.append(
                f"fold {fold}: node_keys_sha256 {bundle.node_keys_sha256!r} != {ref['node_keys_sha256']!r}"
            )
    if mismatches:
        raise protocol.T013Error("P01-T007 identity check failed during preflight: " + "; ".join(mismatches))
    return {
        "checked": True,
        "status": "pass",
        "source_sha256": ref["source_sha256"],
        "node_keys_sha256": ref["node_keys_sha256"],
        "nodes": int(ref["nodes"]),
    }


def run_preflight(
    config: protocol.BacktestConfig,
    *,
    argv: Optional[Sequence[str]] = None,
    takeover_stale: bool = False,
    memory_available_bytes: Optional[int] = None,
    disk_free_bytes: Optional[int] = None,
    vram_free_bytes: Optional[int] = None,
    missing_dependencies: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """执行机器可读预检：协议、隔离、依赖、锁、资源、两折拟合数据与小探针。"""
    started = time.perf_counter()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    with ledger.single_worker(config, "preflight", takeover_stale=takeover_stale):
        ledger.append_command_log(config.output_dir, "preflight", argv)
        batch_ledger = ledger.SessionLedger.load_or_create(config)
        ledger.record_limits_history(config, reason="preflight")

        proto_id = protocol.protocol_identity_payload()
        plan = matrix.plan_payload(config)
        protocol.write_json_atomic(config.output_dir / protocol.DELIVERY_FILES["config"], config.snapshot())
        protocol.write_json_atomic(config.output_dir / protocol.DELIVERY_FILES["plan"], plan)

        deps = ledger.dependency_report(missing_override=missing_dependencies)
        res = ledger.resource_report(
            config,
            memory_available_bytes=memory_available_bytes,
            disk_free_bytes=disk_free_bytes,
            vram_free_bytes=vram_free_bytes,
        )

        # 加载两折拟合数据（严禁解码 eval 或 2023-04..12）
        demand_path = config.resolve_demand_path()
        bundles = {
            fold: t013_data.load_fold_fit_bundle(
                fold, demand_path=demand_path, stage="preflight"
            )
            for fold in protocol.FOLDS
        }
        p01_id_check: Dict[str, Any]
        if config.p01_reference_check:
            p01_id_check = _verify_p01_fit_identity(bundles)
        else:
            p01_id_check = {"checked": False, "status": "skipped_fixture"}

        probe = ledger.run_compute_probe(config.device)

        fold_identities = {fold: b.identity_payload() for fold, b in bundles.items()}
        rms_summary = {fold: b.rms_info for fold, b in bundles.items()}
        masks_summary = {
            fold: {
                "scope": b.masks_info["scope"],
                "fitting_month_count": b.masks_info["fitting_month_count"],
                "activity_counts": b.masks_info["activity_counts"],
                "constant_count": b.masks_info["constant_count"],
                "nonconstant_count": b.masks_info["nonconstant_count"],
            }
            for fold, b in bundles.items()
        }

        passed = (
            deps["status"] == "pass"
            and res["status"] == "pass"
            and probe["status"] == "pass"
        )
        reasons: List[str] = []
        if deps["status"] != "pass":
            reasons.append(f"missing dependencies: {deps['missing']}")
        if res["status"] != "pass":
            reasons.extend(res.get("reasons", []))
        if probe["status"] != "pass":
            reasons.append(probe.get("reason") or "compute probe failed")

        elapsed = max(0.0, time.perf_counter() - started)
        batch_ledger.record(
            execution_id=f"preflight:{uuid.uuid4().hex[:12]}",
            stage="preflight",
            status="pass" if passed else "fail",
            seconds=elapsed,
            device=config.device,
            note="; ".join(reasons),
        )

        report = {
            "scientific_version": protocol.SCIENTIFIC_VERSION,
            "evidence_role": protocol.EVIDENCE_ROLE,
            "eval_labels_used": False,
            "test_labels_used": False,
            "status": "pass" if passed else "fail",
            "reasons": reasons,
            "purpose": config.purpose,
            "device": config.device,
            "config_sha256": protocol.content_sha256(config.science_snapshot()),
            "plan_sha256": plan["plan_sha256"],
            "protocol_identity": proto_id,
            "dependencies": deps,
            "resources": res,
            "compute_probe": probe,
            "p01_t007_identity_preflight": p01_id_check,
            "fold_identities": fold_identities,
            "fold_rms": rms_summary,
            "fold_masks": masks_summary,
            "elapsed_seconds": elapsed,
            "recorded": protocol.utc_now(),
        }
        protocol.write_json_atomic(config.output_dir / protocol.DELIVERY_FILES["preflight"], report)
        if not passed:
            ledger.record_pause(config.output_dir, "preflight", "preflight_failed", report)
            raise protocol.T013Blocked("preflight_failed", report)
        ledger.clear_latest_pause(config.output_dir)
        return report


def _require_preflight_pass(config: protocol.BacktestConfig) -> Dict[str, Any]:
    path = config.output_dir / protocol.DELIVERY_FILES["preflight"]
    doc = _read_optional_json(path)
    if not doc:
        raise protocol.T013Blocked("preflight_missing", {"reason": "preflight.json does not exist; run preflight first"})
    protocol.reject_main_split_artifact(doc, label="preflight.json")
    if doc.get("status") != "pass":
        raise protocol.T013Blocked("preflight_not_passed", {"reason": "preflight.json status is not pass", "preflight": doc})
    if doc.get("config_sha256") != protocol.content_sha256(config.science_snapshot()):
        raise protocol.T013Error("preflight.json belongs to a different scientific configuration")
    return doc


def _require_cost_sample_pass(config: protocol.BacktestConfig) -> Dict[str, Any]:
    path = config.output_dir / protocol.DELIVERY_FILES["cost_sample"]
    doc = _read_optional_json(path)
    if not doc:
        raise protocol.T013Blocked("cost_sample_missing", {"reason": "cost-sample.json does not exist; run cost-sample first"})
    protocol.reject_main_split_artifact(doc, label="cost-sample.json")
    if doc.get("status") != "pass":
        raise protocol.T013Blocked("cost_sample_not_passed", {"reason": "cost-sample.json status is not pass", "cost_sample": doc})
    if doc.get("config_sha256") != protocol.content_sha256(config.science_snapshot()):
        raise protocol.T013Error("cost-sample.json belongs to a different scientific configuration")
    return doc


def _sample_projection_for_history(
    history: Sequence[Mapping[str, Any]],
    *,
    target_epochs: int,
    sample_epochs: int,
    steady_epochs: Sequence[int],
) -> Dict[str, Any]:
    records = [r for r in history if int(r.get("epoch", 0)) <= int(sample_epochs)]
    t_sample = float(sum(float(r.get("wall_seconds", 0.0)) for r in records))
    by_epoch = {int(r.get("epoch", 0)): float(r.get("wall_seconds", 0.0)) for r in records}
    missing = [int(ep) for ep in steady_epochs if int(ep) not in by_epoch]
    if len(records) < int(sample_epochs) or missing:
        raise protocol.T013Error(
            f"cost-sample requires epochs 1..{sample_epochs} and steady epochs {list(steady_epochs)}; missing={missing}"
        )
    steady_median = float(statistics.median(by_epoch[int(ep)] for ep in steady_epochs))
    projection = t_sample + protocol.COST_FACTOR * float(int(target_epochs) - int(sample_epochs)) * steady_median
    return {
        "T_sample_seconds": t_sample,
        "sample_epochs": int(sample_epochs),
        "steady_epochs": [int(ep) for ep in steady_epochs],
        "steady_median_seconds": steady_median,
        "target_epochs": int(target_epochs),
        "projection_seconds": float(projection),
        "formula": "T_sample + 2*(target_epoch - sample_epochs)*median(steady_epochs)",
    }


def run_cost_sample(
    config: protocol.BacktestConfig,
    *,
    argv: Optional[Sequence[str]] = None,
    clock_override: Optional[Any] = None,
) -> Dict[str, Any]:
    """对 6 块首候选执行 10 轮采样，外推 44 条拟合成本 + 30% 余量并执行预算门控。"""
    with ledger.single_worker(config, "cost-sample"):
        ledger.append_command_log(config.output_dir, "cost-sample", argv)
        _require_preflight_pass(config)
        batch_ledger = ledger.SessionLedger.load_or_create(config, require_existing=True)

        demand_path = config.resolve_demand_path()
        bundles = {
            fold: t013_data.load_fold_fit_bundle(fold, demand_path=demand_path, stage="cost-sample")
            for fold in protocol.FOLDS
        }
        val_baselines = {
            fold: baselines.compute_fit_validation_baselines(bundle)
            for fold, bundle in bundles.items()
        }

        specs = matrix.resolve_matrix(config)
        sampled = matrix.sampled_specs(specs)
        block_projections: Dict[str, Dict[str, Any]] = {}
        sample_entries: List[Dict[str, Any]] = []

        for spec in sampled:
            t_dir = trajectory_dir(config.output_dir, spec.trajectory_id)
            status_doc = _read_optional_json(t_dir / protocol.TRAJECTORY_FILES["status"])
            rec_path = t_dir / protocol.TRAJECTORY_FILES["last_recovery"]

            need_run = True
            restore: Optional[engine.RestoreState] = None
            if status_doc and status_doc.get("state") == "completed":
                need_run = False
            elif rec_path.is_file():
                restore = _load_recovery_payload(rec_path)
                if restore.completed_epoch >= config.sample_epochs:
                    need_run = False

            if need_run:
                exec_id = f"cost-sample:{spec.trajectory_id}:{uuid.uuid4().hex[:10]}"
                started = time.perf_counter()
                result = engine.run_trajectory(
                    bundles[spec.fold],
                    config,
                    spec,
                    learning_rate=float(spec.learning_rate),
                    restore=restore,
                    max_epoch=config.sample_epochs,
                    on_epoch_complete=lambda tr, td=t_dir: _save_epoch_snapshot(td, tr),
                    clock=clock_override,
                )
                elapsed = max(0.0, time.perf_counter() - started)
                batch_ledger.record(
                    execution_id=exec_id,
                    stage="cost-sample",
                    status=result.status,
                    seconds=elapsed,
                    device=config.device,
                    trajectory_id=spec.trajectory_id,
                    note=f"sampled to epoch {result.completed_epoch}",
                )
                _persist_fit_result(
                    config.output_dir,
                    config,
                    bundles[spec.fold],
                    result,
                    execution_id=exec_id,
                    ledger_id=batch_ledger.ledger_id,
                    elapsed_seconds=elapsed,
                    val_baselines=val_baselines[spec.fold],
                )
                history = result.history
            else:
                hist_doc = _read_json(t_dir / protocol.TRAJECTORY_FILES["history"])
                history = list(hist_doc["epochs"])

            proj = _sample_projection_for_history(
                history,
                target_epochs=spec.epochs,
                sample_epochs=config.sample_epochs,
                steady_epochs=config.steady_epochs,
            )
            proj["block_id"] = spec.block_id
            proj["trajectory_id"] = spec.trajectory_id
            proj["sample_limit_ok"] = proj["T_sample_seconds"] <= float(config.limits.sample_seconds)
            proj["fit_limit_ok"] = proj["projection_seconds"] <= float(config.limits.time_seconds)
            block_projections[spec.block_id] = proj
            sample_entries.append(proj)

        # 投影全部 44 条拟合剩余耗时
        remaining_fitting_seconds = 0.0
        per_trajectory_remaining: List[Dict[str, Any]] = []
        for spec in specs:
            proj = block_projections[spec.block_id]
            t_dir = trajectory_dir(config.output_dir, spec.trajectory_id)
            status_doc = _read_optional_json(t_dir / protocol.TRAJECTORY_FILES["status"])
            rec_path = t_dir / protocol.TRAJECTORY_FILES["last_recovery"]
            if status_doc and status_doc.get("state") == "completed":
                rem = 0.0
                state = "completed"
            elif rec_path.is_file():
                restored = _load_recovery_payload(rec_path)
                rem_epochs = max(0, spec.epochs - int(restored.completed_epoch))
                rem = protocol.COST_FACTOR * float(rem_epochs) * float(proj["steady_median_seconds"])
                state = f"epoch_{restored.completed_epoch}"
            else:
                rem = float(proj["projection_seconds"])
                state = "pending"
            remaining_fitting_seconds += rem
            per_trajectory_remaining.append(
                {
                    "trajectory_id": spec.trajectory_id,
                    "block_id": spec.block_id,
                    "state": state,
                    "remaining_seconds": rem,
                }
            )

        spent = batch_ledger.total_charged_seconds()
        reserve_fraction = protocol.REPORT_RESERVE_FACTOR - 1.0
        report_reserve = reserve_fraction * remaining_fitting_seconds
        total_required = spent + remaining_fitting_seconds + report_reserve

        reasons: List[str] = []
        for entry in sample_entries:
            if not entry["sample_limit_ok"]:
                reasons.append(
                    f"{entry['trajectory_id']}: sample {entry['T_sample_seconds']:.3f}s > "
                    f"limit {config.limits.sample_seconds}s"
                )
            if not entry["fit_limit_ok"]:
                reasons.append(
                    f"{entry['trajectory_id']}: projected fit {entry['projection_seconds']:.3f}s > "
                    f"limit {config.limits.time_seconds}s"
                )
        if total_required > float(config.limits.spend_seconds):
            reasons.append(
                f"total required {total_required:.3f}s (spent {spent:.3f}s + remaining "
                f"{remaining_fitting_seconds:.3f}s + 30% reserve {report_reserve:.3f}s) > "
                f"spend_seconds limit {config.limits.spend_seconds}s"
            )

        passed = not reasons
        doc = {
            "scientific_version": protocol.SCIENTIFIC_VERSION,
            "evidence_role": protocol.EVIDENCE_ROLE,
            "config_sha256": protocol.content_sha256(config.science_snapshot()),
            "status": "pass" if passed else "fail",
            "reasons": reasons,
            "device": config.device,
            "sample_epochs": int(config.sample_epochs),
            "steady_epochs": [int(e) for e in config.steady_epochs],
            "report_reserve_fraction": reserve_fraction,
            "spent_seconds": spent,
            "remaining_fitting_seconds": remaining_fitting_seconds,
            "report_reserve_seconds": report_reserve,
            "total_required_seconds": total_required,
            "spend_limit_seconds": float(config.limits.spend_seconds),
            "time_limit_seconds": float(config.limits.time_seconds),
            "sample_limit_seconds": float(config.limits.sample_seconds),
            "blocks": block_projections,
            "entries": sample_entries,
            "per_trajectory": per_trajectory_remaining,
            "recorded": protocol.utc_now(),
        }
        protocol.write_json_atomic(config.output_dir / protocol.DELIVERY_FILES["cost_sample"], doc)
        if not passed:
            ledger.record_pause(config.output_dir, "cost-sample", "cost_gate_exceeded", doc)
            raise protocol.T013Blocked("cost_gate_exceeded", doc)
        ledger.clear_latest_pause(config.output_dir)
        return doc


def _resolve_learning_rate_for_spec(
    output_dir: Path, spec: matrix.TrajectorySpec
) -> float:
    if spec.stage_role == "screening":
        if spec.learning_rate is None:
            raise protocol.T013Error(f"{spec.trajectory_id}: screening spec missing learning_rate")
        return float(spec.learning_rate)
    block = matrix.BlockSpec(fold=spec.fold, model=spec.model)
    sel_path = selection_file(output_dir, block)
    sel_doc = _read_optional_json(sel_path)
    if not sel_doc:
        raise protocol.T013Blocked(
            "selection_required",
            {
                "reason": (
                    f"{spec.trajectory_id} ({spec.stage_role}) requires block {block.block_id} "
                    f"learning-rate selection at {sel_path} first"
                )
            },
        )
    protocol.reject_main_split_artifact(sel_doc, label=f"selection {block.block_id}")
    return float(sel_doc["selected_learning_rate"])


def _execute_single_trajectory(
    config: protocol.BacktestConfig,
    spec: matrix.TrajectorySpec,
    bundle: t013_data.FoldFitBundle,
    val_baselines: Mapping[str, Any],
    batch_ledger: ledger.SessionLedger,
    *,
    stage_name: str,
    resume_from: Optional[Path] = None,
    force_resume: bool = False,
) -> Dict[str, Any]:
    t_dir = trajectory_dir(config.output_dir, spec.trajectory_id)
    status_doc = _read_optional_json(t_dir / protocol.TRAJECTORY_FILES["status"])
    if status_doc and status_doc.get("state") == "completed":
        if force_resume:
            return {"trajectory_id": spec.trajectory_id, "state": "already_completed", **status_doc}
        return {"trajectory_id": spec.trajectory_id, "state": "already_completed", **status_doc}

    lr = _resolve_learning_rate_for_spec(config.output_dir, spec)

    restore: Optional[engine.RestoreState] = None
    if resume_from is not None:
        restore = _load_recovery_payload(resume_from)
    else:
        local_rec = t_dir / protocol.TRAJECTORY_FILES["last_recovery"]
        if local_rec.is_file():
            restore = _load_recovery_payload(local_rec)
        elif force_resume:
            raise protocol.T013Error(
                f"resume requested for {spec.trajectory_id}, but no recovery checkpoint exists at {local_rec}"
            )

    exec_id = f"{stage_name}:{spec.trajectory_id}:{uuid.uuid4().hex[:10]}"
    started = time.perf_counter()
    result = engine.run_trajectory(
        bundle,
        config,
        spec,
        learning_rate=lr,
        restore=restore,
        max_epoch=spec.epochs,
        on_epoch_complete=lambda tr, td=t_dir: _save_epoch_snapshot(td, tr),
    )
    elapsed = max(0.0, time.perf_counter() - started)
    batch_ledger.record(
        execution_id=exec_id,
        stage=stage_name,
        status=result.status,
        seconds=elapsed,
        device=config.device,
        trajectory_id=spec.trajectory_id,
        note=f"completed epoch {result.completed_epoch}/{spec.epochs} (resumed={restore is not None})",
    )
    saved_status = _persist_fit_result(
        config.output_dir,
        config,
        bundle,
        result,
        execution_id=exec_id,
        ledger_id=batch_ledger.ledger_id,
        elapsed_seconds=elapsed,
        val_baselines=val_baselines,
    )
    return {
        "trajectory_id": spec.trajectory_id,
        "fold": spec.fold,
        "model": spec.model,
        "stage_role": spec.stage_role,
        "model_seed": int(spec.model_seed),
        "repeat_role": spec.repeat_role,
        "learning_rate": float(result.learning_rate),
        "resumed": restore is not None,
        "resumed_from_epoch": int(restore.completed_epoch) if restore is not None else 0,
        "state": saved_status["state"],
        "completed_epoch": saved_status["completed_epoch"],
        "best_epoch": saved_status["best_epoch"],
        "best_validation_MSE": saved_status["best_validation_MSE"],
        "best_validation_MAE": saved_status["best_validation_MAE"],
        "init_digest": saved_status["init_digest"],
    }


def run_fit(
    config: protocol.BacktestConfig,
    *,
    trajectory_id: Optional[str] = None,
    block: Optional[str] = None,
    all_screening: bool = False,
    all_pending: bool = False,
    attempt: Optional[int] = None,
    resume_from: Optional[Path] = None,
    argv: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """执行单条或批量合法轨迹拟合（严格校验预检、成本门、选模前置与主切分拒止）。"""
    del attempt  # T013 单轨迹使用统一目录与账本执行 ID 追踪
    if resume_from is not None:
        protocol.reject_main_split_artifact(resume_from, label="resume_from")

    with ledger.single_worker(config, "fit"):
        ledger.append_command_log(config.output_dir, "fit", argv)
        _require_preflight_pass(config)
        _require_cost_sample_pass(config)
        batch_ledger = ledger.SessionLedger.load_or_create(config, require_existing=True)

        specs = matrix.resolve_matrix(config)
        targets: List[matrix.TrajectorySpec] = []
        if trajectory_id is not None:
            targets = [matrix.spec_by_id(specs, trajectory_id)]
        elif all_screening:
            targets = [s for s in specs if s.stage_role == "screening"]
        elif all_pending:
            for s in specs:
                if s.stage_role == "screening":
                    targets.append(s)
                else:
                    sel_path = selection_file(
                        config.output_dir, matrix.BlockSpec(fold=s.fold, model=s.model)
                    )
                    if sel_path.is_file():
                        targets.append(s)
        else:
            raise protocol.T013Error(
                "fit requires --trajectory <id>, --all-screening, or --all-pending"
            )

        if block is not None:
            b_spec = matrix.block_by_id(block)
            targets = [s for s in targets if s.fold == b_spec.fold and s.model == b_spec.model]
            if not targets:
                raise protocol.T013Error(f"no fit targets matched block {block!r}")

        if resume_from is not None and len(targets) != 1:
            raise protocol.T013Error("--resume-from can only be used with a single --trajectory")

        demand_path = config.resolve_demand_path()
        needed_folds = sorted({s.fold for s in targets})
        bundles = {
            fold: t013_data.load_fold_fit_bundle(fold, demand_path=demand_path, stage="fit")
            for fold in needed_folds
        }
        val_baselines = {
            fold: baselines.compute_fit_validation_baselines(bundle)
            for fold, bundle in bundles.items()
        }

        results: List[Dict[str, Any]] = []
        for spec in targets:
            res = _execute_single_trajectory(
                config,
                spec,
                bundles[spec.fold],
                val_baselines[spec.fold],
                batch_ledger,
                stage_name="fit",
                resume_from=resume_from,
                force_resume=False,
            )
            results.append(res)

        return {
            "scientific_version": protocol.SCIENTIFIC_VERSION,
            "evidence_role": protocol.EVIDENCE_ROLE,
            "stage": "fit",
            "eval_labels_used": False,
            "test_labels_used": False,
            "fitted_count": len(results),
            "trajectories": results,
        }


def run_resume(
    config: protocol.BacktestConfig,
    *,
    trajectory_id: str,
    attempt: Optional[int] = None,
    resume_from: Optional[Path] = None,
    argv: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """从最后完整轮次原子断点恢复单条轨迹，并验证科学计算身份与主切分拒止。"""
    del attempt
    if resume_from is not None:
        protocol.reject_main_split_artifact(resume_from, label="resume_from")

    with ledger.single_worker(config, "resume"):
        ledger.append_command_log(config.output_dir, "resume", argv)
        _require_preflight_pass(config)
        _require_cost_sample_pass(config)
        batch_ledger = ledger.SessionLedger.load_or_create(config, require_existing=True)

        specs = matrix.resolve_matrix(config)
        spec = matrix.spec_by_id(specs, trajectory_id)
        bundle = t013_data.load_fold_fit_bundle(
            spec.fold, demand_path=config.resolve_demand_path(), stage="resume"
        )
        val_baselines = baselines.compute_fit_validation_baselines(bundle)
        res = _execute_single_trajectory(
            config,
            spec,
            bundle,
            val_baselines,
            batch_ledger,
            stage_name="resume",
            resume_from=resume_from,
            force_resume=True,
        )
        return {
            "scientific_version": protocol.SCIENTIFIC_VERSION,
            "evidence_role": protocol.EVIDENCE_ROLE,
            "stage": "resume",
            "eval_labels_used": False,
            "test_labels_used": False,
            **res,
        }


def _load_and_verify_trajectory_record(
    output_dir: Path,
    spec: matrix.TrajectorySpec,
    *,
    expected_lr: Optional[float] = None,
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """从已落盘轨迹目录加载并独立校验 completeness、finiteness 与 earliest best epoch。"""
    t_dir = trajectory_dir(output_dir, spec.trajectory_id)
    if not t_dir.is_dir():
        return None, [f"{spec.trajectory_id}: directory missing"]
    protocol.reject_main_split_artifact(t_dir, label=spec.trajectory_id)

    missing_files = [
        rel
        for key, rel in protocol.TRAJECTORY_FILES.items()
        if not (t_dir / rel).is_file()
    ]
    if missing_files:
        return None, [f"{spec.trajectory_id}: missing file(s) {missing_files}"]

    try:
        cfg_doc = _read_json(t_dir / protocol.TRAJECTORY_FILES["config"])
        status_doc = _read_json(t_dir / protocol.TRAJECTORY_FILES["status"])
        history_doc = _read_json(t_dir / protocol.TRAJECTORY_FILES["history"])
        grad_doc = _read_json(t_dir / protocol.TRAJECTORY_FILES["gradients"])
        scores_doc = _read_json(t_dir / protocol.TRAJECTORY_FILES["scores"])
        metrics_doc = _read_json(t_dir / protocol.TRAJECTORY_FILES["metrics"])
        init_doc = _read_json(t_dir / protocol.TRAJECTORY_FILES["init_digest"])
        baselines_doc = _read_json(t_dir / protocol.TRAJECTORY_FILES["baselines"])
        fit_diag_doc = _read_json(t_dir / protocol.TRAJECTORY_FILES["fit_diagnostics"])
        with np.load(t_dir / protocol.TRAJECTORY_FILES["arrays"], allow_pickle=False) as loaded:
            val_pred = np.array(loaded["validation_prediction"], dtype=np.float64)
            val_gold = np.array(loaded["validation_targets"], dtype=np.float64)
    except Exception as exc:
        return None, [f"{spec.trajectory_id}: unreadable trajectory evidence ({exc})"]

    problems: List[str] = []
    if status_doc.get("state") != "completed":
        problems.append(f"{spec.trajectory_id}: state is {status_doc.get('state')!r}, expected 'completed'")
    if int(status_doc.get("completed_epoch", -1)) != int(spec.epochs):
        problems.append(
            f"{spec.trajectory_id}: completed_epoch {status_doc.get('completed_epoch')} != {spec.epochs}"
        )
    if int(metrics_doc.get("parameter_count", -1)) != int(protocol.MODEL_SPECS[spec.model]["param_count"]):
        problems.append(
            f"{spec.trajectory_id}: parameter_count {metrics_doc.get('parameter_count')} != "
            f"{protocol.MODEL_SPECS[spec.model]['param_count']}"
        )
    if expected_lr is not None and float(cfg_doc.get("learning_rate", -1.0)) != float(expected_lr):
        problems.append(
            f"{spec.trajectory_id}: learning_rate {cfg_doc.get('learning_rate')} != expected {expected_lr}"
        )

    history = list(history_doc.get("epochs") or [])
    if len(history) != int(spec.epochs):
        problems.append(f"{spec.trajectory_id}: history length {len(history)} != {spec.epochs}")
    else:
        try:
            earliest_epoch, min_val_mse = engine.earliest_best_epoch_from_history(history)
            best_epoch = int((metrics_doc.get("best") or {}).get("epoch", -1))
            if best_epoch != earliest_epoch:
                problems.append(
                    f"{spec.trajectory_id}: metrics best_epoch {best_epoch} != earliest min epoch {earliest_epoch}"
                )
            best_mse = float((metrics_doc.get("validation") or {}).get("best", {}).get("MSE", float("nan")))
            if not math.isfinite(best_mse) or abs(best_mse - min_val_mse) > 1e-9 * max(1.0, min_val_mse):
                problems.append(
                    f"{spec.trajectory_id}: best validation MSE {best_mse} != history min {min_val_mse}"
                )
            if not (1 <= best_epoch <= spec.epochs):
                problems.append(f"{spec.trajectory_id}: best_epoch {best_epoch} out of 1..{spec.epochs}")
        except protocol.T013Error as exc:
            problems.append(str(exc))

    # 检验所有历史数值和数组有限
    for idx, row in enumerate(history):
        for field in (
            "validation_MSE",
            "validation_MAE",
            "online_train_loss_mixed_parameters",
            "pre_clip_norm_max",
            "wall_seconds",
        ):
            val = row.get(field)
            if val is None or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                problems.append(f"{spec.trajectory_id}: history[{idx}].{field} is not finite")
                break
        if spec.model == "EvolveGCNH":
            topk = row.get("topk_saturation") or {}
            if not topk.get("train") or not topk.get("validation"):
                problems.append(f"{spec.trajectory_id}: history[{idx}] missing topk_saturation")
            elif not topk["train"].get("all_selected_six") or not topk["validation"].get("all_selected_six"):
                problems.append(f"{spec.trajectory_id}: history[{idx}] TopK did not select k=6")

    updates = list(grad_doc.get("updates") or [])
    if not updates:
        problems.append(f"{spec.trajectory_id}: missing update gradient records")
    for idx, urow in enumerate(updates):
        if not math.isfinite(float(urow.get("pre_clip_norm", float("nan")))):
            problems.append(f"{spec.trajectory_id}: update[{idx}] gradient norm non-finite")
            break

    if not (np.isfinite(val_pred).all() and np.isfinite(val_gold).all()):
        problems.append(f"{spec.trajectory_id}: validation arrays contain non-finite values")
    if val_pred.shape != val_gold.shape:
        problems.append(f"{spec.trajectory_id}: validation prediction shape != targets")

    recomputed_val = p01_metrics.error_metrics(val_pred, val_gold)
    saved_val = (metrics_doc.get("validation") or {}).get("best") or {}
    for k in ("MSE", "MAE"):
        if abs(float(recomputed_val[k]) - float(saved_val.get(k, float("nan")))) > 1e-9 * max(1.0, float(recomputed_val[k])):
            problems.append(f"{spec.trajectory_id}: saved best validation {k} differs from arrays.npz")

    best_val_pred_sha = engine.array_sha256(val_pred)
    if (metrics_doc.get("best") or {}).get("validation_prediction_sha256") != best_val_pred_sha:
        problems.append(f"{spec.trajectory_id}: best validation_prediction_sha256 mismatch")

    init_score = scores_doc.get("init") or {}
    best_score = scores_doc.get("best") or {}
    if not init_score or not best_score:
        problems.append(f"{spec.trajectory_id}: missing init or best fixed scores")

    record = {
        "trajectory_id": spec.trajectory_id,
        "fold": spec.fold,
        "model": spec.model,
        "stage_role": spec.stage_role,
        "model_seed": int(spec.model_seed),
        "repeat_role": spec.repeat_role,
        "learning_rate": float(cfg_doc.get("learning_rate", 0.0)),
        "device": str(cfg_doc.get("device", "")),
        "status": status_doc.get("state"),
        "best_epoch": int((metrics_doc.get("best") or {}).get("epoch", 0)),
        "best_validation_mse": float(recomputed_val["MSE"]),
        "best_validation_mae": float(recomputed_val["MAE"]),
        "best_validation_rmse": float(recomputed_val["RMSE"]),
        "init_digest": str(init_doc.get("sha256", "")),
        "history_sha256": protocol.sha256_file(t_dir / protocol.TRAJECTORY_FILES["history"]),
        "best_weights_sha256": protocol.sha256_file(t_dir / protocol.TRAJECTORY_FILES["best_weights"]),
        "arrays_sha256": protocol.sha256_file(t_dir / protocol.TRAJECTORY_FILES["arrays"]),
        "validation_prediction_sha256": best_val_pred_sha,
        "validation_prediction": val_pred,
        "validation_targets": val_gold,
        "history": history,
        "scores": scores_doc,
        "baselines": baselines_doc,
        "fit_diagnostics": fit_diag_doc,
        "parameter_count": int(metrics_doc.get("parameter_count", 0)),
    }
    return record, problems


def run_select(
    config: protocol.BacktestConfig,
    *,
    block: Optional[str] = None,
    argv: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """基于当折 seed 0 筛选候选验证 MSE 选出各块学习率，链接复用为 seed 0/a。"""
    with ledger.single_worker(config, "select"):
        ledger.append_command_log(config.output_dir, "select", argv)
        _require_preflight_pass(config)
        batch_ledger = ledger.SessionLedger.load_or_create(config, require_existing=True)

        specs = matrix.resolve_matrix(config)
        target_blocks = [matrix.block_by_id(block)] if block is not None else list(matrix.all_blocks())
        selected_now: Dict[str, Dict[str, Any]] = {}

        for b_spec in target_blocks:
            screen_specs = matrix.block_screening_specs(specs, b_spec.fold, b_spec.model)
            candidates: List[Dict[str, Any]] = []
            for s in screen_specs:
                rec, probs = _load_and_verify_trajectory_record(
                    config.output_dir, s, expected_lr=s.learning_rate
                )
                if probs or rec is None:
                    raise protocol.T013Blocked(
                        "screening_incomplete",
                        {"block_id": b_spec.block_id, "trajectory_id": s.trajectory_id, "problems": probs},
                    )
                candidates.append(rec)

            sel_doc = engine.select_block_learning_rate(b_spec, candidates)
            protocol.write_json_atomic(selection_file(config.output_dir, b_spec), sel_doc)
            selected_now[b_spec.block_id] = sel_doc

        # 若全部 6 块均有选择文件，生成汇总 selection.json
        all_selections: Dict[str, Dict[str, Any]] = {}
        missing_blocks: List[str] = []
        for b_spec in matrix.all_blocks():
            p = selection_file(config.output_dir, b_spec)
            if p.is_file():
                doc = _read_json(p)
                protocol.reject_main_split_artifact(doc, label=f"selection {b_spec.block_id}")
                all_selections[b_spec.block_id] = doc
            else:
                missing_blocks.append(b_spec.block_id)

        summary_written = False
        if not missing_blocks:
            pairs = matrix.resolved_a_and_b_pairs(all_selections)
            summary = {
                "schema_version": protocol.SCHEMA_VERSION,
                "scientific_version": protocol.SCIENTIFIC_VERSION,
                "evidence_role": protocol.EVIDENCE_ROLE,
                "eval_labels_used": False,
                "test_labels_used": False,
                "all_blocks_selected": True,
                "blocks": all_selections,
                "resolved_pairs": pairs,
                "recorded": protocol.utc_now(),
            }
            summary["selection_sha256"] = protocol.content_sha256(
                {k: v for k, v in summary.items() if k != "recorded"}
            )
            protocol.write_json_atomic(
                config.output_dir / protocol.DELIVERY_FILES["selection"], summary
            )
            summary_written = True

        batch_ledger.record(
            execution_id=f"select:{uuid.uuid4().hex[:10]}",
            stage="select",
            status="completed",
            seconds=0.0,
            device=config.device,
            note=f"selected {[b.block_id for b in target_blocks]}",
        )
        return {
            "scientific_version": protocol.SCIENTIFIC_VERSION,
            "evidence_role": protocol.EVIDENCE_ROLE,
            "stage": "select",
            "eval_labels_used": False,
            "test_labels_used": False,
            "selected_blocks": {k: v["selected_learning_rate"] for k, v in selected_now.items()},
            "all_blocks_selected": summary_written,
            "missing_blocks": missing_blocks,
        }


def evaluate_validation_pairs(
    output_dir: Path,
    config: protocol.BacktestConfig,
    selections: Mapping[str, Mapping[str, Any]],
    records_by_id: Mapping[str, Mapping[str, Any]],
    batch_ledger: ledger.SessionLedger,
) -> Dict[str, Any]:
    """核验全部 18 对 a/b 在当折 validation 上的独立重复性（CPU <= 1e-6, CUDA <= 1e-4）。"""
    pairs_spec = matrix.resolved_a_and_b_pairs(selections)
    pair_rows: List[Dict[str, Any]] = []
    reasons: List[str] = []

    for pair in pairs_spec:
        a_id = pair["trajectory_a"]
        b_id = pair["trajectory_b"]
        a_rec = records_by_id.get(a_id)
        b_rec = records_by_id.get(b_id)
        if a_rec is None or b_rec is None:
            row = {
                **pair,
                "status": "incomplete",
                "reasons": [f"missing completed trajectory a={a_rec is not None} b={b_rec is not None}"],
            }
            pair_rows.append(row)
            reasons.append(f"{pair['pair_id']}: incomplete")
            continue

        # 硬校验 b 是独立训练而非复制 a
        dir_a = trajectory_dir(output_dir, a_id).resolve()
        dir_b = trajectory_dir(output_dir, b_id).resolve()
        b_ledger_entries = batch_ledger.entries_for_trajectory(b_id)
        b_has_own_fit = any(
            e.get("stage") in ("fit", "resume") and e.get("status") == "completed"
            for e in b_ledger_entries
        )
        independent_ok = (
            a_id != b_id
            and dir_a != dir_b
            and b_rec["repeat_role"] == "b"
            and b_has_own_fit
        )

        device_a = a_rec["device"]
        device_b = b_rec["device"]
        same_backend = device_a == device_b and device_a in protocol.DEVICES
        same_init = a_rec["init_digest"] == b_rec["init_digest"]
        tol = protocol.repetition_tolerance_for_device(device_a) if same_backend else float("nan")

        a_mae = float(a_rec["best_validation_mae"])
        b_mae = float(b_rec["best_validation_mae"])
        a_pred = np.asarray(a_rec["validation_prediction"], dtype=np.float64)
        b_pred = np.asarray(b_rec["validation_prediction"], dtype=np.float64)
        if a_pred.shape != b_pred.shape or not (np.isfinite(a_pred).all() and np.isfinite(b_pred).all()):
            max_abs = float("inf")
            norm_diff = float("inf")
        else:
            max_abs = float(np.max(np.abs(a_pred - b_pred))) if a_pred.size else 0.0
            norm_diff = abs(a_mae - b_mae) / max(1.0, a_mae, b_mae)

        pair_reasons: List[str] = []
        if not independent_ok:
            pair_reasons.append("b trajectory lacks independent execution record or collides with a")
        if not same_backend:
            pair_reasons.append(f"cross-backend pair {device_a!r} vs {device_b!r}")
        if not same_init:
            pair_reasons.append("paired a/b init_digest mismatch")
        if not math.isfinite(norm_diff) or (same_backend and norm_diff > tol):
            pair_reasons.append(
                f"normalized validation MAE diff {norm_diff:.6g} exceeds tolerance {tol:.6g}"
            )
        if not math.isfinite(max_abs):
            pair_reasons.append("non-finite validation prediction difference")

        passed = len(pair_reasons) == 0
        if not passed:
            reasons.extend(f"{pair['pair_id']}: {msg}" for msg in pair_reasons)
        pair_rows.append(
            {
                **pair,
                "device_a": device_a,
                "device_b": device_b,
                "same_backend": same_backend,
                "same_init_digest": same_init,
                "independent_b_execution": independent_ok,
                "a_best_epoch": int(a_rec["best_epoch"]),
                "b_best_epoch": int(b_rec["best_epoch"]),
                "a_validation_MAE": a_mae,
                "b_validation_MAE": b_mae,
                "normalized_MAE_diff": float(norm_diff),
                "max_abs_prediction_diff": float(max_abs),
                "tolerance": float(tol) if math.isfinite(tol) else None,
                "status": "pass" if passed else "fail",
                "reasons": pair_reasons,
            }
        )

    all_passed = len(pair_rows) == protocol.LOCKED_PAIR_COUNT and all(
        row["status"] == "pass" for row in pair_rows
    )
    return {
        "name": "two_fold_validation_repetition_gate",
        "required_pairs": protocol.LOCKED_PAIR_COUNT,
        "passed_pairs": sum(1 for row in pair_rows if row["status"] == "pass"),
        "status": "pass" if all_passed else "fail",
        "pairs": pair_rows,
        "reasons": reasons,
    }


def evaluate_learning_diagnostics(
    config: protocol.BacktestConfig,
    selections: Mapping[str, Mapping[str, Any]],
    records_by_id: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    """计算全部 6 块 P02 §5 学习有效性及末段诊断（完整记录但非阻断）。"""
    blocks_diag: Dict[str, Dict[str, Any]] = {}
    for block in matrix.all_blocks():
        sel = selections[block.block_id]
        tail_start, tail_end = config.tail_bounds_for_model(block.model)
        per_seed: Dict[str, Any] = {}
        learn_pass = 0
        zero_pass = 0
        tail_pass = 0

        for seed in protocol.MODEL_SEEDS:
            a_id = matrix.effective_a_trajectory_id(block, seed, sel)
            rec = records_by_id[a_id]
            scores = rec["scores"]
            init_train_mse = float((scores["init"]["train"])["MSE"])
            init_val_mse = float((scores["init"]["validation"])["MSE"])
            best_train_mse = float((scores["best"]["train"])["MSE"])
            best_val_mse = float((scores["best"]["validation"])["MSE"])

            train_red = (
                (init_train_mse - best_train_mse) / init_train_mse
                if init_train_mse > 0.0
                else 0.0
            )
            val_red = (
                (init_val_mse - best_val_mse) / init_val_mse
                if init_val_mse > 0.0
                else 0.0
            )
            seed_learn_ok = (
                train_red >= protocol.LEARNING_TRAIN_REDUCTION
                and val_red >= protocol.LEARNING_VAL_REDUCTION
            )

            zero_val_mae = float(rec["baselines"]["scores"]["Zero"]["MAE"])
            best_val_mae = float(rec["best_validation_mae"])
            zero_imp = (
                (zero_val_mae - best_val_mae) / zero_val_mae
                if zero_val_mae > 0.0
                else 0.0
            )
            seed_zero_ok = zero_imp >= protocol.ZERO_MAE_IMPROVEMENT

            val_mses = [float(r["validation_MSE"]) for r in rec["history"]]
            before = min(val_mses[:tail_start])
            full = min(val_mses[:tail_end])
            if before == 0.0 and full == 0.0:
                tail_rel = 0.0
                seed_tail_ok = True
            elif before == 0.0:
                tail_rel = float("inf")
                seed_tail_ok = False
            else:
                tail_rel = (before - full) / max(protocol.TAIL_FLOOR, before)
                seed_tail_ok = tail_rel <= protocol.TAIL_RELATIVE

            learn_pass += int(seed_learn_ok)
            zero_pass += int(seed_zero_ok)
            tail_pass += int(seed_tail_ok)

            # 收集末段与梯度/饱和诊断摘要
            fit_diag = rec.get("fit_diagnostics") or {}
            pre_clips = [float(r["pre_clip_norm_max"]) for r in rec["history"]]
            seed_diag: Dict[str, Any] = {
                "trajectory_id": a_id,
                "best_epoch": int(rec["best_epoch"]),
                "train_MSE_init": init_train_mse,
                "train_MSE_best": best_train_mse,
                "train_MSE_reduction": train_red,
                "validation_MSE_init": init_val_mse,
                "validation_MSE_best": best_val_mse,
                "validation_MSE_reduction": val_red,
                "definite_learning_pass": bool(seed_learn_ok),
                "zero_validation_MAE": zero_val_mae,
                "best_validation_MAE": best_val_mae,
                "beyond_zero_improvement": zero_imp,
                "beyond_zero_pass": bool(seed_zero_ok),
                "tail_interval": [int(tail_start), int(tail_end)],
                "tail_best_before": before,
                "tail_best_full": full,
                "tail_relative_improvement": tail_rel,
                "tail_stability_pass": bool(seed_tail_ok),
                "pre_clip_norm_max": float(max(pre_clips)) if pre_clips else 0.0,
                "pre_clip_norm_median": float(statistics.median(pre_clips)) if pre_clips else 0.0,
            }
            if block.model in ("GRU", "LSTM"):
                seed_diag["hidden_saturation_fraction"] = (
                    (fit_diag.get("saturation") or {}).get("validation_fraction")
                )
            else:
                seed_diag["topk_saturation_best"] = fit_diag.get("topk_saturation_best")
                seed_diag["relu_zero_fraction_validation"] = fit_diag.get(
                    "relu_zero_fraction_validation_best"
                )
            per_seed[str(seed)] = seed_diag

        def_ok = learn_pass >= protocol.MIN_PASSING_SEEDS
        zero_ok = zero_pass >= protocol.MIN_PASSING_SEEDS
        tail_ok = tail_pass >= protocol.MIN_PASSING_SEEDS
        block_ready = bool(def_ok and zero_ok and tail_ok)
        blocks_diag[block.block_id] = {
            "block_id": block.block_id,
            "fold": block.fold,
            "model": block.model,
            "blocking": False,
            "learning_ready": block_ready,
            "definite_learning": {
                "passed_seeds": learn_pass,
                "required_seeds": protocol.MIN_PASSING_SEEDS,
                "status": "pass" if def_ok else "fail",
            },
            "beyond_zero_baseline": {
                "passed_seeds": zero_pass,
                "required_seeds": protocol.MIN_PASSING_SEEDS,
                "status": "pass" if zero_ok else "fail",
            },
            "budget_tail_stability": {
                "tail_interval": [int(tail_start), int(tail_end)],
                "passed_seeds": tail_pass,
                "required_seeds": protocol.MIN_PASSING_SEEDS,
                "status": "pass" if tail_ok else "fail",
            },
            "per_seed": per_seed,
        }

    return {
        "blocking": False,
        "all_blocks_learning_ready": all(b["learning_ready"] for b in blocks_diag.values()),
        "blocks": blocks_diag,
    }


def run_lock(
    config: protocol.BacktestConfig,
    *,
    argv: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """跨两折 6 块统一锁定门：校验 6 块选模、44 条有限拟合与 18 对验证重复，生成不可变 lock.json。"""
    lock_path = config.output_dir / protocol.DELIVERY_FILES["lock"]
    with ledger.single_worker(config, "lock"):
        ledger.append_command_log(config.output_dir, "lock", argv)
        _require_preflight_pass(config)
        _require_cost_sample_pass(config)
        batch_ledger = ledger.SessionLedger.load_or_create(config, require_existing=True)

        # 1. 检查 6 块均已完成 select
        selections: Dict[str, Dict[str, Any]] = {}
        block_problems: List[str] = []
        for block in matrix.all_blocks():
            sel_path = selection_file(config.output_dir, block)
            if not sel_path.is_file():
                block_problems.append(f"missing selection for {block.block_id} ({sel_path})")
                continue
            sel_doc = _read_json(sel_path)
            protocol.reject_main_split_artifact(sel_doc, label=f"selection {block.block_id}")
            body = {k: v for k, v in sel_doc.items() if k != "recorded" and k != "selection_sha256"}
            if sel_doc.get("selection_sha256") != protocol.content_sha256(body):
                block_problems.append(f"{block.block_id}: selection_sha256 tampered or mismatch")
            selections[block.block_id] = sel_doc

        if block_problems:
            raise protocol.T013Blocked("lock_missing_or_invalid_selection", {"reasons": block_problems})

        # 2. 检查全部 44 条轨迹完成且有限、参数量/学习率/初值摘要一致
        specs = matrix.resolve_matrix(config)
        records_by_id: Dict[str, Dict[str, Any]] = {}
        traj_problems: List[str] = []
        for spec in specs:
            block = matrix.BlockSpec(fold=spec.fold, model=spec.model)
            sel = selections[block.block_id]
            expected_lr = (
                float(spec.learning_rate)
                if spec.stage_role == "screening"
                else float(sel["selected_learning_rate"])
            )
            rec, probs = _load_and_verify_trajectory_record(
                config.output_dir, spec, expected_lr=expected_lr
            )
            if probs or rec is None:
                traj_problems.extend(probs)
            else:
                records_by_id[spec.trajectory_id] = rec

        # 检查每个块 seed 0 screening candidates 初值摘要与选模胜者匹配
        for block in matrix.all_blocks():
            sel = selections[block.block_id]
            screen_specs = matrix.block_screening_specs(specs, block.fold, block.model)
            digests = {
                records_by_id[s.trajectory_id]["init_digest"]
                for s in screen_specs
                if s.trajectory_id in records_by_id
            }
            if len(digests) != 1 or next(iter(digests)) != sel.get("seed0_init_digest"):
                traj_problems.append(f"{block.block_id}: seed 0 screening init_digest mismatch")
            # 确认同一块内同 seed 的 a/b 均有相同初值摘要
            for seed in protocol.MODEL_SEEDS:
                a_id = matrix.effective_a_trajectory_id(block, seed, sel)
                b_id = f"{block.fold}-{block.model}-s{seed}-b"
                if a_id in records_by_id and b_id in records_by_id:
                    if records_by_id[a_id]["init_digest"] != records_by_id[b_id]["init_digest"]:
                        traj_problems.append(
                            f"{block.block_id} seed {seed}: a/b init_digest mismatch"
                        )

        if traj_problems:
            raise protocol.T013Blocked(
                "lock_incomplete_or_corrupt_trajectories",
                {"reasons": traj_problems[:40], "total_problems": len(traj_problems)},
            )

        # 3. 18 对 validation a/b 重复门
        pair_gate = evaluate_validation_pairs(
            config.output_dir, config, selections, records_by_id, batch_ledger
        )
        protocol.write_json_atomic(config.output_dir / protocol.DELIVERY_FILES["pair_gate"], pair_gate)
        if pair_gate["status"] != "pass":
            raise protocol.T013Blocked("lock_repetition_gate_failed", pair_gate)

        # 4. 非阻断学习诊断（即使 learning_ready=False 也照常锁定）
        learning_diag = evaluate_learning_diagnostics(config, selections, records_by_id)

        # 5. 构建不可变 lock.json 载荷并校验不覆盖篡改旧锁
        plan_doc = _read_json(config.output_dir / protocol.DELIVERY_FILES["plan"])
        preflight_doc = _read_json(config.output_dir / protocol.DELIVERY_FILES["preflight"])
        cost_doc = _read_json(config.output_dir / protocol.DELIVERY_FILES["cost_sample"])

        trajectories_manifest: Dict[str, Any] = {}
        for spec in specs:
            rec = records_by_id[spec.trajectory_id]
            trajectories_manifest[spec.trajectory_id] = {
                "trajectory_id": spec.trajectory_id,
                "fold": spec.fold,
                "model": spec.model,
                "stage_role": spec.stage_role,
                "model_seed": int(spec.model_seed),
                "repeat_role": spec.repeat_role,
                "learning_rate": float(rec["learning_rate"]),
                "best_epoch": int(rec["best_epoch"]),
                "best_validation_MSE": float(rec["best_validation_mse"]),
                "best_validation_MAE": float(rec["best_validation_mae"]),
                "init_digest": rec["init_digest"],
                "history_sha256": rec["history_sha256"],
                "best_weights_sha256": rec["best_weights_sha256"],
                "arrays_sha256": rec["arrays_sha256"],
                "validation_prediction_sha256": rec["validation_prediction_sha256"],
            }

        locked_a_ids = []
        locked_b_ids = []
        for pair in pair_gate["pairs"]:
            locked_a_ids.append(pair["trajectory_a"])
            locked_b_ids.append(pair["trajectory_b"])

        lock_body: Dict[str, Any] = {
            "schema_version": protocol.SCHEMA_VERSION,
            "scientific_version": protocol.SCIENTIFIC_VERSION,
            "evidence_role": protocol.EVIDENCE_ROLE,
            "eval_split_name": protocol.EVAL_SPLIT_NAME,
            "eval_unlocked": True,
            "eval_labels_used_before_lock": False,
            "test_labels_used": False,
            "config_sha256": protocol.content_sha256(config.science_snapshot()),
            "protocol_identity_sha256": protocol.protocol_identity_sha256(),
            "plan_sha256": plan_doc["plan_sha256"],
            "preflight_sha256": protocol.sha256_file(config.output_dir / protocol.DELIVERY_FILES["preflight"]),
            "cost_sample_sha256": protocol.sha256_file(config.output_dir / protocol.DELIVERY_FILES["cost_sample"]),
            "fold_identities": preflight_doc["fold_identities"],
            "block_count": len(selections),
            "total_trajectories": len(trajectories_manifest),
            "locked_a_ids": locked_a_ids,
            "locked_b_ids": locked_b_ids,
            "selections": selections,
            "trajectories": trajectories_manifest,
            "validation_repetition_gate": {
                "status": pair_gate["status"],
                "passed_pairs": pair_gate["passed_pairs"],
                "required_pairs": pair_gate["required_pairs"],
                "pair_gate_sha256": protocol.content_sha256(pair_gate),
                "pairs": pair_gate["pairs"],
            },
            "learning_diagnostics": learning_diag,
            "cost_sample_status": cost_doc["status"],
        }
        lock_sha = protocol.content_sha256(lock_body)
        lock_payload = {**lock_body, "lock_sha256": lock_sha, "locked_at": protocol.utc_now()}

        if lock_path.is_file():
            existing = _read_json(lock_path)
            if existing.get("lock_sha256") != lock_sha:
                raise protocol.T013Error(
                    "immutable lock.json already exists with a different lock_sha256; refusing overwrite"
                )
            return existing

        protocol.write_json_atomic(lock_path, lock_payload)
        batch_ledger.record(
            execution_id=f"lock:{lock_sha[:12]}",
            stage="lock",
            status="completed",
            seconds=0.0,
            device=config.device,
            note="two-fold lock frozen",
        )
        return lock_payload
