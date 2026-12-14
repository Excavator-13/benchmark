"""T008 EvolveGCN-H 分阶段实验工作流核心编排器。

本模块负责将 `preflight`、`fit`、`resume`、`select`、`stage`、`diagnose`、
`report`、`recompute`、`compare`、`summarize-shuffled`、`budget-debit` 串联起来，
确保：
1. 每次正式执行均校验 `protocol-t008-evolvegcn-h.binding.json` 与 `r0/region/r1`
   冻结计划，并严格绑定独立账本 `p02-t008-evolvegcn-h-v1-20261211-01`（与 `T006` /
   `T008-LSTM` 账本物理与校验隔离）；
2. `fit`/`resume` 通过 `WorkerLock`、`Watchdog`（8 GiB RSS / 6 GiB 可用内存 / 3600s
   单次限制 / <= 5s 采样）与 10 轮 1.3 倍成本外推门控安全执行，不写测试标签，
   每轮原子落盘 `recovery/last.pt` 与 `epoch-timing.json`；
3. 支持同档位 `a` 门控准入 `b`、仅 `tail` 失败向更高轮次档位 parent-linked
   continuation，及全量 `a/b` 就绪后才解锁的四窗口 `report`。
"""

from __future__ import annotations

import os
from pathlib import Path
import time
import uuid
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from benchmark.nograph_baseline import metrics as p01_metrics

from . import (
    artifacts,
    checkpoints,
    checks,
    data as ev_data,
    diagnostics,
    engine as ev_engine,
    graph as ev_graph,
    model as ev_model,
    plan as ev_plan,
    protocol,
    recovery,
    report as ev_report,
    resources,
    selection,
    stages,
)


def _resolve_plan_and_tier(
    request: Mapping[str, Any],
) -> Tuple[ev_plan.ExperimentPlan, ev_plan.Tier]:
    resolved = ev_plan.resolve_request(request)
    if resolved is None:
        raise ev_plan.PlanError("a staged plan JSON and --tier are required")
    plan_obj, tier_obj = resolved
    if str(request.get("purpose", "development")) == "formal":
        ev_plan.require_formal_plan(plan_obj)
    return plan_obj, tier_obj


def _resolve_ledger(
    purpose: str,
    ledger_path: Optional[Path],
    batch_id: Optional[str],
    *,
    allow_create: bool = False,
) -> Optional[Tuple[resources.Ledger, Path, str]]:
    resolved_batch = str(batch_id or resources.T008_EVOLVEGCNH_BATCH_ID)
    if purpose == "formal":
        target = Path(ledger_path) if ledger_path else resources.T008_EVOLVEGCNH_LEDGER_PATH
        ledger = resources.require_formal_ledger(
            target, resolved_batch, allow_create=allow_create
        )
        return ledger, target.resolve(), resolved_batch
    if ledger_path is not None:
        target = Path(ledger_path)
        ledger = resources.Ledger(
            target, batch_id=resolved_batch, require_existing=not allow_create
        )
        if allow_create and not target.is_file():
            ledger.record(
                execution_id=f"init:{uuid.uuid4().hex[:8]}",
                run_id="ledger-init",
                seconds=0.0,
                kind="measured",
                status="completed",
                note="initialize development batch ledger",
            )
        return ledger, target.resolve(), resolved_batch
    return None


@resources.account_stage
def run_preflight(request: Mapping[str, Any]) -> Dict[str, Any]:
    """执行前置环境、绑定、需求与图拓扑、覆盖掩码、磁盘内存检查及首次正式账本初始化。"""
    resources.check_stage_budget()
    purpose = protocol.validate_purpose(str(request.get("purpose", "development")))
    plan_obj, tier_obj = _resolve_plan_and_tier(request)

    dataset = str(request.get("dataset") or plan_obj.dataset)
    mode = str(request.get("mode") or plan_obj.mode)
    if dataset != plan_obj.dataset or mode != plan_obj.mode:
        raise protocol.ProtocolError(
            f"request ({dataset}, {mode}) does not match plan ({plan_obj.dataset}, {plan_obj.mode})"
        )

    device = str(request.get("device") or "cpu")
    ev_model.set_determinism(0, 1, device)
    deps = resources.dependency_report()
    target_root = (
        artifacts.default_root(purpose)
        if request.get("output_dir") is None
        else Path(request["output_dir"]).parent
    )
    avail = resources.resource_availability(output_path=target_root)
    if (purpose == "formal" or request.get("enforce_resource_limits")) and avail.get("status") != "pass":
        raise resources.ResourceError(
            f"preflight resource checks failed ({avail.get('failed')}): "
            f"memory={avail.get('memory_available_bytes')}, disk={avail.get('disk_free_bytes')}"
        )
    if any(item.get("status") != "pass" for item in deps.values()):
        missing = [k for k, v in deps.items() if v.get("status") != "pass"]
        raise resources.ResourceError(f"missing required dependencies: {missing}")

    demand_path = Path(request["demand_path"]) if request.get("demand_path") else None
    graph_path = Path(request["graph_path"]) if request.get("graph_path") else None
    req_pub = request.get("require_published_shape")

    adapter = ev_data.load_demand_data(
        dataset, mode=mode, demand_path=demand_path, require_published_shape=req_pub
    )
    source_graph = ev_graph.load_source_graph(
        adapter, graph_path=graph_path, require_published_shape=req_pub
    )
    shuffle_seed = request.get("shuffle_seed")
    if plan_obj.graph_mode == "shuffled" and shuffle_seed is None:
        shuffle_seed = 0
    exec_graph = ev_graph.resolve_execution_graph(
        source_graph, graph_mode=plan_obj.graph_mode, shuffle_seed=shuffle_seed
    )

    # 校验预备阶段只读拟合与基线，绝不访问测试窗标签
    fit_arrays = adapter.fit_arrays()
    fit_arrays.assert_no_test_labels()
    rms_info = adapter.training_rms()
    val_baselines = ev_data.naive_validation_baselines(fit_arrays)

    ledger_tuple = _resolve_ledger(
        purpose,
        Path(request["ledger_path"]) if request.get("ledger_path") else None,
        request.get("batch_id"),
        allow_create=True,
    )
    ledger_info = None
    if ledger_tuple is not None:
        ledger_obj, l_path, l_batch = ledger_tuple
        if not l_path.is_file():
            ledger_obj.record(
                execution_id=f"preflight:{uuid.uuid4().hex[:10]}",
                run_id=str(request.get("run_id") or "preflight"),
                seconds=0.0,
                kind="measured",
                status="completed",
                note="formal preflight ledger initialization",
            )
        ledger_info = ledger_obj.payload_view()

    preflight_report: Dict[str, Any] = {
        "operation": "preflight",
        "scientific_version": plan_obj.scientific_version,
        "purpose": purpose,
        "dataset": dataset,
        "mode": mode,
        "graph_mode": plan_obj.graph_mode,
        "shuffle_seed": shuffle_seed,
        "tier_id": tier_obj.id,
        "plan_sha256": plan_obj.sha256,
        "protocol_sha256": plan_obj.protocol_sha256(),
        "test_labels_used": False,
        "data": adapter.identity(),
        "training_rms": rms_info,
        "graph": exec_graph.provenance(),
        "validation_baselines": val_baselines,
        "dependencies": deps,
        "resources": avail,
        "ledger": ledger_info,
    }

    if request.get("output_dir"):
        out = Path(request["output_dir"])
        run_dir = artifacts.reserve_run(
            out.name,
            purpose=purpose,
            operation="preflight",
            output_root=out.parent,
        )
        ev_graph.save_graph_artifacts(run_dir, exec_graph)
        artifacts.write_json(run_dir, "plan.json", ev_plan.snapshot_document(plan_obj, tier_obj))
        artifacts.write_json(run_dir, "preflight.json", preflight_report)
        plan_binding_block = ev_plan.plan_block(plan_obj, tier_obj)
        cfg_doc = {
            "artifact_format_version": protocol.ARTIFACT_FORMAT_VERSION,
            "scientific_version": plan_obj.scientific_version,
            "run_id": run_dir.run_id,
            "operation": "preflight",
            "dataset": dataset,
            "mode": mode,
            "purpose": purpose,
            "plan": plan_binding_block,
        }
        artifacts.write_json(run_dir, "config.json", cfg_doc)
        prov = artifacts.provenance_payload(
            purpose=purpose,
            operation="preflight",
            config={"dataset": dataset, "mode": mode, "graph_mode": plan_obj.graph_mode},
            roles={},
            data_identity=adapter.provenance(),
            source_record=artifacts.capture_source(run_dir),
            environment=artifacts.capture_environment(device),
            plan=plan_binding_block,
            extra={"run_id": run_dir.run_id, "graph": exec_graph.provenance()},
        )
        artifacts.write_json(run_dir, "provenance.json", prov)
        if request.get("argv"):
            artifacts.write_command(run_dir, request["argv"])
        artifacts.set_status(
            run_dir, "completed", run_id=run_dir.run_id, operation="preflight", message="preflight passed"
        )
        preflight_report["run_dir"] = str(run_dir.path.resolve())

    return preflight_report


def _execute_trajectory(
    *,
    operation: str,
    run_dir: artifacts.RunDirectory,
    purpose: str,
    plan_obj: ev_plan.ExperimentPlan,
    tier_obj: ev_plan.Tier,
    fit_config: protocol.FitConfig,
    adapter: ev_data.DemandDataAdapter,
    exec_graph: ev_graph.ExecutionGraph,
    roles: Mapping[str, Any],
    condition: Mapping[str, Any],
    ledger_tuple: Optional[Tuple[resources.Ledger, Path, str]],
    restore_state: Optional[ev_engine.RestoreState],
    parent_info: Optional[Mapping[str, Any]],
    enforce_cost_gate: bool,
    takeover_stale: bool,
    argv: Optional[Sequence[str]],
    inject_hooks: Optional[ev_engine.Hooks] = None,
) -> Dict[str, Any]:
    ev_model.set_determinism(fit_config.seed, fit_config.threads, fit_config.device)
    plan_binding_block = ev_plan.plan_block(plan_obj, tier_obj)
    source_record = artifacts.capture_source(run_dir)
    env_record = artifacts.capture_environment(fit_config.device)
    artifacts.write_environment(run_dir, fit_config.device)
    graph_identity_payload = ev_graph.save_graph_artifacts(run_dir, exec_graph)
    fit_arrays = adapter.fit_arrays()
    fit_arrays.assert_no_test_labels()
    val_baselines = ev_data.naive_validation_baselines(fit_arrays)
    rms_info = adapter.training_rms()

    controls = {
        "complete": len(fit_config.deviations(tier=tier_obj)) == 0,
        "deviations": fit_config.deviations(tier=tier_obj),
    }

    config_doc: Dict[str, Any] = {
        "artifact_format_version": protocol.ARTIFACT_FORMAT_VERSION,
        "scientific_version": plan_obj.scientific_version,
        "run_id": run_dir.run_id,
        "operation": operation,
        "dataset": adapter.dataset,
        "mode": adapter.mode,
        "purpose": purpose,
        "plan": plan_binding_block,
        "config": fit_config.to_payload(),
        "roles": dict(roles),
        "protocol_controls": controls,
        "condition": dict(condition),
    }
    if parent_info is not None:
        config_doc["parent_run_id"] = parent_info.get("parent_run_id")
        config_doc["parent_dir"] = parent_info.get("parent_dir")
        config_doc["parent_recovery_sha256"] = parent_info.get("parent_recovery_sha256")
        config_doc["parent_target_epoch"] = parent_info["parent_config"].epochs

    artifacts.write_json(run_dir, "plan.json", ev_plan.snapshot_document(plan_obj, tier_obj))
    artifacts.write_json(run_dir, "config.json", config_doc)
    prov = artifacts.provenance_payload(
        purpose=purpose,
        operation=operation,
        config=fit_config.to_payload(),
        roles=roles,
        data_identity=adapter.provenance(),
        source_record=source_record,
        environment=env_record,
        plan=plan_binding_block,
        extra={
            "run_id": run_dir.run_id,
            "graph": graph_identity_payload,
            "condition": dict(condition),
        },
    )
    artifacts.write_json(run_dir, "provenance.json", prov)
    if argv:
        artifacts.write_command(run_dir, argv)
    artifacts.write_json(run_dir, "baselines.json", val_baselines)
    artifacts.write_json(run_dir, "preprocessing.json", rms_info)

    execution_id = f"{operation}:{run_dir.run_id}:{uuid.uuid4().hex[:8]}"
    inherited_ids: List[str] = []
    if parent_info is not None and parent_info.get("inherited_ledger"):
        inherited_ids = list(parent_info["inherited_ledger"].get("trajectory_execution_ids") or [])
    trajectory_ids = [*inherited_ids, execution_id]

    ledger_obj: Optional[resources.Ledger] = None
    ledger_meta: Optional[Dict[str, Any]] = None
    lock: Optional[resources.WorkerLock] = None
    if ledger_tuple is not None:
        ledger_obj, l_path, l_batch = ledger_tuple
        if ledger_obj.remaining_seconds() <= 0:
            raise resources.BatchBudgetExceeded("batch cumulative 12h wall-clock budget is exhausted")
        lock = resources.WorkerLock(
            resources.worker_lock_path(l_path),
            {"run_id": run_dir.run_id, "operation": operation, "execution_id": execution_id},
        )
        lock_state = lock.acquire(takeover_stale=takeover_stale)
        if lock_state.get("status") != "acquired":
            raise resources.ResourceError(lock_state.get("reason") or "failed to acquire worker lock")
        ledger_meta = {
            **ledger_obj.payload_view(),
            "trajectory_execution_ids": trajectory_ids,
        }

    started_wall = time.monotonic()
    setup_seconds = 0.0
    cost_sample_result: Optional[Dict[str, Any]] = None
    watchdog = resources.Watchdog(
        sampler=lambda: resources.sample_process_tree_rss(os.getpid()),
        started_at=started_wall,
    )
    watchdog.sample_once()
    if watchdog.pause_reason() is not None:
        raise ev_engine.PauseRequest("watchdog_stop", watchdog.pause_reason())
    watchdog.start()

    def _check_stop() -> None:
        if watchdog.pause_reason() is not None:
            raise ev_engine.PauseRequest("watchdog_stop", watchdog.pause_reason())
        if inject_hooks and inject_hooks.check_stop:
            inject_hooks.check_stop()
        if ledger_obj is not None:
            spent = float(time.monotonic() - started_wall)
            if spent >= protocol.FIT_SECONDS:
                raise ev_engine.PauseRequest(
                    "single_fit_limit_reached",
                    {"elapsed_seconds": spent, "limit": protocol.FIT_SECONDS},
                )
            if ledger_obj.effective_used_seconds(excluding=execution_id) + spent >= protocol.BATCH_SECONDS:
                raise ev_engine.PauseRequest(
                    "batch_budget_exhausted",
                    {"elapsed_seconds": spent, "limit": protocol.BATCH_SECONDS},
                )

    def _on_setup_complete(traj: ev_engine.Trajectory) -> None:
        nonlocal setup_seconds
        setup_seconds = max(0.0, float(time.monotonic() - started_wall))
        if inject_hooks and inject_hooks.on_setup_complete:
            inject_hooks.on_setup_complete(traj)

    def _publish_epoch_checkpoint(traj: ev_engine.Trajectory) -> None:
        # 原子更新 last_recovery 检查点及 epoch-timing sidecar
        best_dict = None if traj.best is None else traj.best.manifest()
        best_model = None if traj.best is None else traj.best.model_state
        best_opt = None if traj.best is None else traj.best.optimizer_state
        current_ledger_meta = (
            {
                **ledger_obj.payload_view(),
                "trajectory_execution_ids": trajectory_ids,
            }
            if ledger_obj is not None
            else {
                "version": 1,
                "batch_id": "development-offline",
                "path": str((run_dir.path / "ledger.json").resolve()),
                "ledger_id": "development-offline",
                "effective_used_seconds": float(time.monotonic() - started_wall),
                "trajectory_execution_ids": trajectory_ids,
            }
        )
        payload = checkpoints.last_payload(
            fit_config,
            completed_epoch=traj.completed_epoch,
            updates=traj.updates,
            model_state=traj.model.state_dict(),
            optimizer_state=traj.optimizer.state_dict(),
            scale=traj.scale,
            history=traj.history,
            scores=traj.scores,
            update_records=traj.update_records,
            best=best_dict,
            best_model_state=best_model,
            best_optimizer_state=best_opt,
            random_states=traj.random_states(),
            data=adapter.provenance(),
            graph_identity=graph_identity_payload,
            condition=condition,
            execution={"source": source_record, "environment": env_record},
            ledger=current_ledger_meta,
            plan=plan_binding_block,
        )
        checkpoints.save_atomic(run_dir.path / protocol.RUN_DIRECTORY_FILES["last_recovery"], payload)
        artifacts.write_json(
            run_dir,
            "epoch-timing.json",
            {"epochs": {str(k): v for k, v in traj.epoch_seconds_map().items()}},
        )

    def _after_epoch(traj: ev_engine.Trajectory) -> None:
        nonlocal cost_sample_result
        if inject_hooks and inject_hooks.after_epoch:
            inject_hooks.after_epoch(traj)
        if (
            enforce_cost_gate
            and cost_sample_result is None
            and traj.completed_epoch >= protocol.COST_SAMPLE_EPOCHS
            and fit_config.epochs > protocol.COST_SAMPLE_EPOCHS
        ):
            rem = (
                ledger_obj.remaining_seconds()
                if ledger_obj is not None
                else protocol.BATCH_SECONDS
            )
            gate = resources.cost_gate(
                traj.history,
                epochs=fit_config.epochs,
                setup_seconds=setup_seconds,
                batch_active_seconds=protocol.BATCH_SECONDS - rem,
            )
            cost_sample_result = gate
            artifacts.write_json(run_dir, "cost.json", gate)
            if gate.get("status") == "fail":
                raise ev_engine.PauseRequest("cost_gate_rejected", gate)

    combined_hooks = ev_engine.Hooks(
        on_setup_complete=_on_setup_complete,
        on_epoch_complete=lambda traj: (
            _publish_epoch_checkpoint(traj),
            inject_hooks.on_epoch_complete(traj) if inject_hooks and inject_hooks.on_epoch_complete else None,
        )[-1]
        if False
        else None,
        after_epoch=_after_epoch,
        after_update=inject_hooks.after_update if inject_hooks else None,
        clock=inject_hooks.clock if inject_hooks else None,
        check_stop=_check_stop,
    )
    # 明确绑定 on_epoch_complete
    def _on_epoch_done(traj: ev_engine.Trajectory) -> None:
        _publish_epoch_checkpoint(traj)
        if inject_hooks and inject_hooks.on_epoch_complete:
            inject_hooks.on_epoch_complete(traj)
    combined_hooks.on_epoch_complete = _on_epoch_done

    try:
        fit_result = ev_engine.run_trajectory(
            fit_arrays,
            exec_graph,
            fit_config,
            hooks=combined_hooks,
            restore=restore_state,
            tier=tier_obj,
        )
    finally:
        elapsed_total = max(0.0, float(time.monotonic() - started_wall))
        watchdog.stop()
        if lock is not None:
            lock.release()

    # 写出运行结果与计费状态
    if ledger_obj is not None:
        final_status = "completed" if not fit_result.paused else "paused"
        ledger_obj.record(
            execution_id=execution_id,
            run_id=run_dir.run_id,
            seconds=elapsed_total,
            kind="measured",
            status=final_status,
            note=f"{operation} seed={fit_config.seed} lr={fit_config.learning_rate} epochs={fit_config.epochs}",
        )
        artifacts.write_json(
            run_dir,
            "billing.json",
            {
                "ledger_id": ledger_obj.payload["ledger_id"],
                "batch_id": ledger_obj.batch_id,
                "execution_id": execution_id,
                "execution_seconds": elapsed_total,
                "trajectory_seconds": (
                    float(parent_info.get("inherited_fit_seconds", 0.0)) + elapsed_total
                    if parent_info
                    else elapsed_total
                ),
            },
        )

    best_ckpt = checkpoints.best_payload(
        fit_config,
        best=fit_result.best,
        model_state=fit_result.best_model_state,
        optimizer_state=fit_result.best_optimizer_state,
        scale=fit_result.scale,
        condition=condition,
        graph_identity=graph_identity_payload,
        parameter_report=fit_result.parameter_report,
        plan=plan_binding_block,
    )
    checkpoints.save_best(run_dir.path / protocol.RUN_DIRECTORY_FILES["best_weights"], best_ckpt)

    # 仅持久化验证窗预测与标签数组，绝不写入任何测试标签或测试输入
    np.savez(
        run_dir.path / "arrays.npz",
        validation_prediction=np.ascontiguousarray(fit_result.validation_prediction, dtype=np.float64),
        validation_targets=np.ascontiguousarray(fit_result.validation_targets, dtype=np.float64),
        preprocessing_values=np.ascontiguousarray(fit_arrays.preprocessing_values, dtype=np.float64),
    )

    artifacts.write_json(run_dir, "history.json", {"epochs": fit_result.history})
    artifacts.write_json(run_dir, "scores.json", fit_result.scores)
    artifacts.write_json(run_dir, "gradients.json", {"updates": fit_result.update_records})
    artifacts.write_json(run_dir, "fit-diagnostics.json", fit_result.fit_diagnostics)
    metrics_payload = {
        "scientific_version": plan_obj.scientific_version,
        "artifact_format_version": protocol.ARTIFACT_FORMAT_VERSION,
        "dataset": adapter.dataset,
        "mode": adapter.mode,
        "graph_mode": fit_config.graph_mode,
        "shuffle_seed": fit_config.shuffle_seed,
        "parameter_count": fit_result.parameter_count,
        "best": fit_result.best,
        "validation": {"best": fit_result.validation_metrics, "initial": fit_result.initial_validation},
        "cuda_memory": fit_result.cuda_memory,
        "watchdog": watchdog.payload(),
    }
    artifacts.write_json(run_dir, "metrics.json", metrics_payload)

    state_str = "paused" if fit_result.paused else "completed"
    artifacts.set_status(
        run_dir,
        state_str,
        run_id=run_dir.run_id,
        operation=operation,
        completed_epoch=fit_result.completed_epoch,
        pause=fit_result.pause,
        message="trajectory paused cleanly" if fit_result.paused else "trajectory completed",
    )

    recompute_check = checks.recompute_run(run_dir.path)
    return {
        "operation": operation,
        "run_id": run_dir.run_id,
        "run_dir": str(run_dir.path.resolve()),
        "state": state_str,
        "paused": fit_result.paused,
        "pause": fit_result.pause,
        "dataset": adapter.dataset,
        "mode": adapter.mode,
        "graph_mode": fit_config.graph_mode,
        "shuffle_seed": fit_config.shuffle_seed,
        "seed": fit_config.seed,
        "learning_rate": fit_config.learning_rate,
        "epochs": fit_config.epochs,
        "completed_epoch": fit_result.completed_epoch,
        "parameter_count": fit_result.parameter_count,
        "validation_metrics": fit_result.validation_metrics,
        "best": fit_result.best,
        "cost_gate": cost_sample_result,
        "recompute": recompute_check,
        "condition_id": condition["condition_id"],
    }


def run_fit(request: Mapping[str, Any]) -> Dict[str, Any]:
    """从头初始化运行一条 EvolveGCN-H 训练轨迹。"""
    purpose = protocol.validate_purpose(str(request.get("purpose", "development")))
    plan_obj, tier_obj = _resolve_plan_and_tier(request)

    out_dir = Path(request["output_dir"])
    if purpose == "formal" or request.get("enforce_resource_limits"):
        avail = resources.resource_availability(output_path=out_dir.parent)
        if avail.get("status") != "pass":
            raise resources.ResourceError(
                f"insufficient system resources for fit ({avail.get('failed')}): "
                f"memory={avail.get('memory_available_bytes')}, disk={avail.get('disk_free_bytes')}"
            )

    dataset = str(request.get("dataset") or plan_obj.dataset)
    mode = str(request.get("mode") or plan_obj.mode)
    graph_mode = str(request.get("graph_mode") or plan_obj.graph_mode)
    shuffle_seed = request.get("shuffle_seed")
    seed = int(request.get("seed", 0))
    lr = float(request.get("lr") if request.get("lr") is not None else plan_obj.learning_rates[0])
    device = str(request.get("device") or "cpu")
    repeat_role = str(request.get("repeat_role") or "a")
    if repeat_role not in protocol.REPEAT_ROLES:
        raise protocol.ProtocolError(f"unsupported repeat_role {repeat_role!r}")

    if request.get("reference_selection"):
        ref_sel = artifacts.read_json(Path(request["reference_selection"]))
        if lr != float(ref_sel["selected_learning_rate"]):
            raise protocol.ProtocolError(
                f"control fit lr={lr} must match reference selection {ref_sel['selected_learning_rate']}"
            )

    fit_config = protocol.FitConfig(
        model=plan_obj.model,
        graph_mode=graph_mode,
        shuffle_seed=shuffle_seed,
        seed=seed,
        learning_rate=lr,
        epochs=int(request.get("epochs") or tier_obj.epochs),
        grad_clip=float(request.get("grad_clip") or protocol.GRAD_CLIP_NORM),
        threads=int(request.get("threads") or 1),
        device=device,
        diagnostic_epochs=tuple(request.get("diagnostic_epochs") or tier_obj.diagnostic_epochs),
        allowed_learning_rates=plan_obj.learning_rates,
    ).validate(tier=tier_obj if request.get("epochs") is None else None, expected_graph_mode=plan_obj.graph_mode)

    adapter = ev_data.load_demand_data(
        dataset,
        mode=mode,
        demand_path=Path(request["demand_path"]) if request.get("demand_path") else None,
        require_published_shape=request.get("require_published_shape"),
    )
    source_graph = ev_graph.load_source_graph(
        adapter,
        graph_path=Path(request["graph_path"]) if request.get("graph_path") else None,
        require_published_shape=request.get("require_published_shape"),
    )
    exec_graph = ev_graph.resolve_execution_graph(
        source_graph, graph_mode=fit_config.graph_mode, shuffle_seed=fit_config.shuffle_seed
    )

    run_dir = artifacts.reserve_run(
        out_dir.name,
        purpose=purpose,
        operation="fit",
        output_root=out_dir.parent,
    )

    tier_cond = ev_plan.condition_tier_fields(plan_obj, tier_obj)
    condition = protocol.condition_identity(
        fit_config,
        dataset=dataset,
        mode=mode,
        data_sha256=adapter.demand.source_sha256,
        keys_sha256=adapter.keys_sha256,
        protocol_sha256=plan_obj.protocol_sha256(),
        source_edges_sha256=exec_graph.source_edges_sha256,
        exec_edges_sha256=exec_graph.exec_edges_sha256,
        coverage_sha256=exec_graph.coverage_sha256,
        **tier_cond,
    )
    ledger_tuple = _resolve_ledger(
        purpose,
        Path(request["ledger_path"]) if request.get("ledger_path") else None,
        request.get("batch_id"),
        allow_create=bool(request.get("allow_create_ledger", False)),
    )

    return _execute_trajectory(
        operation="fit",
        run_dir=run_dir,
        purpose=purpose,
        plan_obj=plan_obj,
        tier_obj=tier_obj,
        fit_config=fit_config,
        adapter=adapter,
        exec_graph=exec_graph,
        roles={"repeat_role": repeat_role, "seed": seed},
        condition=condition,
        ledger_tuple=ledger_tuple,
        restore_state=None,
        parent_info=None,
        enforce_cost_gate=bool(request.get("enforce_cost_gate", purpose == "formal")),
        takeover_stale=bool(request.get("takeover_stale", False)),
        argv=request.get("argv"),
        inject_hooks=request.get("hooks"),
    )


def run_resume(request: Mapping[str, Any]) -> Dict[str, Any]:
    """基于 parent-linked 恢复点安全续训或升档至更高轮次档位（500 -> 800 -> 1200）。"""
    purpose = protocol.validate_purpose(str(request.get("purpose", "development")))
    plan_obj, tier_obj = _resolve_plan_and_tier(request)
    if purpose == "formal" or request.get("enforce_resource_limits"):
        avail = resources.resource_availability(output_path=Path(request["output_dir"]).parent)
        if avail.get("status") != "pass":
            raise resources.ResourceError(
                f"insufficient system resources for resume ({avail.get('failed')})"
            )

    parent_info = recovery.load_parent(
        Path(request["parent_dir"]),
        ledger_path=Path(request["ledger_path"]) if request.get("ledger_path") else None,
        batch_id=request.get("batch_id"),
        resolved_plan=plan_obj,
        tier_id=tier_obj.id,
    )
    fit_config: protocol.FitConfig = parent_info["effective_config"]

    adapter = ev_data.load_demand_data(
        plan_obj.dataset,
        mode=plan_obj.mode,
        demand_path=Path(request["demand_path"]) if request.get("demand_path") else None,
        require_published_shape=request.get("require_published_shape"),
    )
    source_graph = ev_graph.load_source_graph(
        adapter,
        graph_path=Path(request["graph_path"]) if request.get("graph_path") else None,
        require_published_shape=request.get("require_published_shape"),
    )
    exec_graph = ev_graph.resolve_execution_graph(
        source_graph, graph_mode=fit_config.graph_mode, shuffle_seed=fit_config.shuffle_seed
    )

    out_dir = Path(request["output_dir"])
    run_dir = artifacts.reserve_run(
        out_dir.name,
        purpose=purpose,
        operation="resume",
        output_root=out_dir.parent,
    )

    tier_cond = ev_plan.condition_tier_fields(plan_obj, tier_obj)
    condition = protocol.condition_identity(
        fit_config,
        dataset=plan_obj.dataset,
        mode=plan_obj.mode,
        data_sha256=adapter.demand.source_sha256,
        keys_sha256=adapter.keys_sha256,
        protocol_sha256=plan_obj.protocol_sha256(),
        source_edges_sha256=exec_graph.source_edges_sha256,
        exec_edges_sha256=exec_graph.exec_edges_sha256,
        coverage_sha256=exec_graph.coverage_sha256,
        **tier_cond,
    )

    bound = parent_info["inherited_ledger"]
    ledger_tuple = _resolve_ledger(
        purpose,
        Path(bound["path"]),
        bound["batch_id"],
        allow_create=False,
    )
    parent_roles = artifacts.read_json(Path(parent_info["parent_dir"]) / "config.json").get("roles") or {}

    return _execute_trajectory(
        operation="resume",
        run_dir=run_dir,
        purpose=purpose,
        plan_obj=plan_obj,
        tier_obj=tier_obj,
        fit_config=fit_config,
        adapter=adapter,
        exec_graph=exec_graph,
        roles=parent_roles,
        condition=condition,
        ledger_tuple=ledger_tuple,
        restore_state=parent_info["restore"],
        parent_info=parent_info,
        enforce_cost_gate=False,
        takeover_stale=bool(request.get("takeover_stale", False)),
        argv=request.get("argv"),
        inject_hooks=request.get("hooks"),
    )


@resources.account_stage
def run_select(request: Mapping[str, Any]) -> Dict[str, Any]:
    """选出最优 seed 0 学习率并持久化 selection.json（链接复用为 0/a）。"""
    purpose = protocol.validate_purpose(str(request.get("purpose", "development")))
    ref_payload = (
        artifacts.read_json(Path(request["reference_selection"]))
        if request.get("reference_selection")
        else None
    )
    payload = selection.build_selection_payload(
        [Path(p) for p in request["candidates"]],
        reference_selection=ref_payload,
    )
    out_dir = Path(request["output_dir"])
    run_dir = artifacts.reserve_run(
        out_dir.name,
        purpose=purpose,
        operation="select",
        output_root=out_dir.parent,
    )
    artifacts.write_json(run_dir, "selection.json", payload)
    if request.get("argv"):
        artifacts.write_command(run_dir, request["argv"])
    artifacts.set_status(
        run_dir,
        "completed",
        run_id=run_dir.run_id,
        operation="select",
        selected_learning_rate=payload["selected_learning_rate"],
        message="learning-rate selection frozen",
    )
    return {
        "operation": "select",
        "run_dir": str(run_dir.path.resolve()),
        "selection_path": str((run_dir.path / "selection.json").resolve()),
        **payload,
    }


@resources.account_stage
def run_diagnose(request: Mapping[str, Any]) -> Dict[str, Any]:
    """评估 a/b 门控、阶段决策及按需内部对照触发判据。"""
    result = diagnostics.diagnose_block(
        selection_path=Path(request["selection"]),
        a_dirs={int(k): Path(v) for k, v in request["a_runs"].items()},
        b_dirs={int(k): Path(v) for k, v in (request.get("b_runs") or {}).items()},
        gru_reference=request.get("gru_reference"),
        ledger_path=Path(request["ledger_path"]) if request.get("ledger_path") else None,
        batch_id=request.get("batch_id"),
    )
    if request.get("output_dir"):
        out_dir = Path(request["output_dir"])
        purpose = protocol.validate_purpose(str(request.get("purpose", "development")))
        run_dir = artifacts.reserve_run(
            out_dir.name,
            purpose=purpose,
            operation="diagnose",
            output_root=out_dir.parent,
        )
        artifacts.write_json(run_dir, "diagnostics.json", result)
        if request.get("argv"):
            artifacts.write_command(run_dir, request["argv"])
        artifacts.set_status(
            run_dir,
            "completed" if result["learning_ready"] else "incomplete",
            run_id=run_dir.run_id,
            operation="diagnose",
            learning_ready=result["learning_ready"],
        )
        result["output_dir"] = str(run_dir.path.resolve())
    return result


@resources.account_stage
def run_stage(request: Mapping[str, Any]) -> Dict[str, Any]:
    """返回基于当前证据的显式阶段转移授权决策（run_b / next_tier / report / stop）。"""
    diag = diagnostics.diagnose_block(
        selection_path=Path(request["selection"]),
        a_dirs={int(k): Path(v) for k, v in request["a_runs"].items()},
        b_dirs={int(k): Path(v) for k, v in (request.get("b_runs") or {}).items()},
        gru_reference=request.get("gru_reference"),
        ledger_path=Path(request["ledger_path"]) if request.get("ledger_path") else None,
        batch_id=request.get("batch_id"),
    )
    return {
        "operation": "stage",
        "learning_ready": diag["learning_ready"],
        "stage_decision": diag["stage_decision"],
        "control_trigger": diag["control_trigger"],
        "a_stage_status": diag["a_stage"]["status"],
    }


@resources.account_stage
def run_report(request: Mapping[str, Any]) -> Dict[str, Any]:
    """经门控核验解锁后生成四窗口测试报告与自包含脱机复算归档。"""
    return ev_report.build_test_report(
        selection_path=Path(request["selection"]),
        a_dirs={int(k): Path(v) for k, v in request["a_runs"].items()},
        b_dirs={int(k): Path(v) for k, v in request["b_runs"].items()},
        output_dir=Path(request["output_dir"]),
        demand_path=Path(request["demand_path"]) if request.get("demand_path") else None,
        graph_path=Path(request["graph_path"]) if request.get("graph_path") else None,
        require_published_shape=request.get("require_published_shape"),
        ledger_path=Path(request["ledger_path"]) if request.get("ledger_path") else None,
        batch_id=request.get("batch_id"),
        allow_dev=str(request.get("purpose", "development")) == "development",
        command_args=request.get("argv"),
    )


def run_recompute(request: Mapping[str, Any]) -> Dict[str, Any]:
    return checks.recompute_run(
        Path(request["run_dir"]),
        tolerance=float(request.get("tolerance", protocol.RECOMPUTE_TOLERANCE)),
        output_path=Path(request["output_path"]) if request.get("output_path") else None,
    )


def run_compare(request: Mapping[str, Any]) -> Dict[str, Any]:
    return checks.compare_runs(
        Path(request["run_a"]),
        Path(request["run_b"]),
        tolerance=float(request.get("tolerance", protocol.REPETITION_TOLERANCE)),
        output_path=Path(request["output_path"]) if request.get("output_path") else None,
    )


def run_summarize_shuffled(request: Mapping[str, Any]) -> Dict[str, Any]:
    return checks.summarize_shuffled_runs(
        [Path(p) for p in request["run_dirs"]],
        output_path=Path(request["output_path"]) if request.get("output_path") else None,
    )


def run_budget_debit(request: Mapping[str, Any]) -> Dict[str, Any]:
    purpose = protocol.validate_purpose(str(request.get("purpose", "development")))
    ledger_tuple = _resolve_ledger(
        purpose,
        Path(request["ledger_path"]) if request.get("ledger_path") else None,
        request.get("batch_id"),
        allow_create=False,
    )
    assert ledger_tuple is not None
    ledger_obj, _, _ = ledger_tuple
    entry = ledger_obj.register_debit(
        debit_id=str(request["debit_id"]),
        seconds=float(request["seconds"]),
        reason=str(request.get("note") or request.get("reason") or "manual budget debit"),
    )
    return {
        "operation": "budget-debit",
        "debit": entry,
        "ledger": ledger_obj.payload_view(),
    }
