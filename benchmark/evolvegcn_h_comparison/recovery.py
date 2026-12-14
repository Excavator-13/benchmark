"""父子链式恢复与同条件更高轮次档位续训校验模块。

续训规则：
1. 绝不原地覆盖或改写父目录；每次 resume/extend 均新建独立子运行目录，记录父 run_id、
   父 recovery SHA256 与公共 condition_id；
2. 强制核对数据表哈希、节点键哈希、graph_mode、shuffle_seed、source/exec/coverage 哈希、
   模型配置、协议绑定与源码/执行环境；
3. 核对继承自同一独立 T008 EvolveGCN-H 账本的执行记录与已计费时长，防止丢失/重置预算；
4. 支持同条件升档延续训练（例如 500 轮 -> 800 轮 -> 1200 轮）。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from . import artifacts, checkpoints, protocol, resources
from . import engine as ev_engine
from . import model as ev_model

ENVIRONMENT_FIELDS = (
    "python_version",
    "platform",
    "device",
    "packages",
)


class RecoveryError(protocol.ProtocolError):
    """当父轨迹不满足续训一致性、图身份约束或预算约束时抛出。"""


def remaining_budget_seconds(
    ledger_path: Optional[Path],
    *,
    batch_id: str = resources.T008_EVOLVEGCNH_BATCH_ID,
) -> Optional[float]:
    if ledger_path is None:
        return None
    path = Path(ledger_path)
    if not path.exists():
        return protocol.BATCH_SECONDS
    return resources.Ledger(path, batch_id=batch_id, require_existing=True).remaining_seconds()


def load_parent(
    parent_dir: Path,
    *,
    ledger_path: Optional[Path] = None,
    batch_id: Optional[str] = None,
    resolved_plan: Optional[Any] = None,
    tier_id: Optional[str] = None,
) -> Dict[str, Any]:
    from . import plan as ev_plan

    directory = Path(parent_dir)
    if not directory.is_dir():
        raise RecoveryError(f"parent run directory does not exist: {directory}")
    config_doc = artifacts.read_json(directory / "config.json")
    provenance = artifacts.read_json(directory / "provenance.json")
    binding = ev_plan.verify_plan_binding(directory)
    parent_plan = binding["plan"] if binding is not None else None
    parent_tier = binding["tier"] if binding is not None else None
    target_tier = None
    extending = False

    if resolved_plan is not None:
        target_tier = resolved_plan.tier(tier_id) if tier_id is not None else None
        if binding is None:
            raise RecoveryError("a staged resume parent must carry its frozen plan binding")
        extending = bool(
            target_tier is not None
            and parent_tier is not None
            and target_tier.epochs > parent_tier.epochs
            and resolved_plan.scientific_version == parent_plan.scientific_version
        )
        if resolved_plan.sha256 != binding["plan_sha256"]:
            parent_snapshot = parent_plan.snapshot()
            target_snapshot = resolved_plan.snapshot()
            parent_tiers = parent_snapshot.pop("tiers")
            target_tiers = target_snapshot.pop("tiers")
            if (
                not extending
                or parent_snapshot != target_snapshot
                or target_tiers[: len(parent_tiers)] != parent_tiers
                or resolved_plan.tier_index(target_tier.id) < len(parent_tiers)
            ):
                raise RecoveryError(
                    "resume plan differs from parent frozen plan; extension may only append higher epoch tiers"
                )

    try:
        if binding is None:
            protocol.validate_protocol_identity(provenance)
        else:
            protocol.validate_protocol_identity(
                provenance,
                scientific_version=binding["plan"].scientific_version,
                identity=binding["protocol_identity"],
            )
    except protocol.ProtocolError as exc:
        raise RecoveryError(f"{directory}: {exc}") from exc

    status_doc = artifacts.read_json(directory / "status.json")
    if config_doc.get("operation") not in {"fit", "resume"}:
        raise RecoveryError(
            f"{directory} is a {config_doc.get('operation')!r} run; only fit or resume runs are recoverable"
        )

    recovery_path = directory / protocol.RUN_DIRECTORY_FILES["last_recovery"]
    try:
        payload = checkpoints.load_last(recovery_path)
    except protocol.ProtocolError as exc:
        raise RecoveryError(str(exc)) from exc

    stored_config = protocol.FitConfig.from_payload(
        payload["config"],
        tier=parent_tier,
        allowed_learning_rates=parent_plan.learning_rates if parent_plan is not None else None,
        expected_graph_mode=parent_plan.graph_mode if parent_plan is not None else None,
    )
    parent_config = protocol.FitConfig.from_payload(
        config_doc["config"],
        tier=parent_tier,
        allowed_learning_rates=parent_plan.learning_rates if parent_plan is not None else None,
        expected_graph_mode=parent_plan.graph_mode if parent_plan is not None else None,
    )
    if binding is not None:
        checkpoint_plan = (payload.get("plan") or {}).get("plan_sha256")
        if checkpoint_plan != binding["plan_sha256"]:
            raise RecoveryError(f"{directory}: last recovery checkpoint is not bound to parent plan")
    if stored_config.to_payload() != parent_config.to_payload():
        raise RecoveryError(
            f"{directory}: recovery config does not match parent config.json"
        )

    # 核对数据与图身份（graph_mode / shuffle_seed / source_edges / exec_edges / coverage）
    data = provenance.get("data") or {}
    checkpoint_data = payload.get("data") or {}
    for field in ("source_sha256", "node_keys_sha256", "dataset", "mode"):
        if checkpoint_data.get(field) != data.get(field):
            raise RecoveryError(
                f"{directory}: recovery data.{field} mismatch ({checkpoint_data.get(field)!r} vs {data.get(field)!r})"
            )

    graph_meta = provenance.get("graph") or {}
    ckpt_graph = payload.get("graph_identity") or {}
    for field in (
        "dataset",
        "graph_mode",
        "shuffle_seed",
        "source_edges_sha256",
        "exec_edges_sha256",
        "coverage_sha256",
    ):
        if ckpt_graph.get(field) != graph_meta.get(field):
            raise RecoveryError(
                f"{directory}: recovery graph.{field} mismatch ({ckpt_graph.get(field)!r} vs {graph_meta.get(field)!r})"
            )

    condition = config_doc.get("condition") or {}
    checkpoint_condition = payload.get("condition") or {}
    if checkpoint_condition.get("condition_id") != condition.get("condition_id"):
        raise RecoveryError(f"{directory}: recovery condition_id mismatch")

    execution = payload.get("execution") or {}
    if not execution.get("source") or not execution.get("environment"):
        raise RecoveryError("recovery checkpoint lacks source/environment identity")
    if execution["source"] != provenance.get("source") or execution["environment"] != provenance.get("environment"):
        raise RecoveryError("parent provenance source/environment differs from recovery checkpoint")

    files = execution["source"].get("files") or {}
    if not files:
        raise RecoveryError("recovery source file inventory is missing")
    for name, entry in files.items():
        current = artifacts.repo_root() / name
        actual = protocol.sha256_file(current) if current.is_file() else None
        if actual != entry.get("sha256"):
            raise RecoveryError(f"current source file changed since parent run: {name}")

    ev_model.set_determinism(parent_config.seed, parent_config.threads, parent_config.device)
    current_env = artifacts.capture_environment(parent_config.device)
    for field in ENVIRONMENT_FIELDS:
        if current_env.get(field) != execution["environment"].get(field):
            raise RecoveryError(f"current runtime environment field {field!r} differs from parent")

    expected_protocol_sha = (
        binding["protocol_sha256"] if binding is not None else protocol.protocol_content_sha256()
    )
    if (provenance.get("protocol") or {}).get("sha256") != expected_protocol_sha:
        raise RecoveryError("current protocol SHA256 differs from parent")

    # 核对继承账本证据
    bound = payload.get("ledger") or {}
    bound_path = bound.get("path")
    if not bound_path or not bound.get("ledger_id") or not bound.get("trajectory_execution_ids"):
        raise RecoveryError("recovery lacks verifiable inherited ledger evidence")
    if ledger_path is not None and Path(ledger_path).resolve() != Path(bound_path).resolve():
        raise RecoveryError("resume ledger path must match parent inherited ledger")
    if not Path(bound_path).is_file():
        raise RecoveryError("inherited ledger file is missing")
    if batch_id is not None and batch_id != bound.get("batch_id"):
        raise RecoveryError("resume batch_id differs from inherited ledger")
    ledger = resources.Ledger(
        Path(bound_path), batch_id=bound["batch_id"], require_existing=True
    )
    if (
        ledger.payload.get("ledger_id") != bound["ledger_id"]
        or ledger.effective_used_seconds() < bound.get("effective_used_seconds", bound.get("active_seconds", 0))
    ):
        raise RecoveryError("inherited ledger was replaced or lost consumed budget")
    entries = {entry["execution_id"]: entry for entry in ledger.payload["entries"]}
    ids = bound["trajectory_execution_ids"]
    if any(identity not in entries for identity in ids):
        raise RecoveryError("inherited trajectory execution IDs missing from ledger")
    for identity in ids:
        entry = entries[identity]
        if (
            entry.get("kind") not in {"measured", "replayed"}
            or not math.isfinite(float(entry.get("seconds", -1)))
            or float(entry.get("seconds", -1)) < 0
            or entry.get("status") == "running"
        ):
            raise RecoveryError(f"inherited billing entry {identity} is incomplete or invalid")
    fit_spent = sum(float(entries[identity]["seconds"]) for identity in ids)
    billing_path = directory / "billing.json"
    if billing_path.is_file():
        billing = artifacts.read_json(billing_path)
        if (
            billing.get("ledger_id") != bound["ledger_id"]
            or billing.get("execution_id") not in ids
            or float(entries[billing["execution_id"]]["seconds"]) < billing.get("execution_seconds", float("inf"))
            or fit_spent < billing.get("trajectory_seconds", float("inf"))
        ):
            raise RecoveryError("inherited ledger lost measured execution time compared to billing.json")

    # 合并精确完成轮耗时 sidecar（若存在）
    timing = directory / "epoch-timing.json"
    if timing.is_file():
        durations = (artifacts.read_json(timing).get("epochs") or {})
        for record in payload["history"]:
            ep_key = str(record["epoch"])
            if ep_key in durations:
                record["wall_seconds"] = durations[ep_key]

    # 检查目标轮次与当前完成轮次关系
    target_epochs = int(target_tier.epochs) if extending and target_tier is not None else int(parent_config.epochs)
    if int(payload["completed_epoch"]) >= target_epochs:
        raise RecoveryError(
            f"{directory} already reached epoch {payload['completed_epoch']} >= target {target_epochs}"
        )

    effective_config = (
        protocol.FitConfig(
            model=parent_config.model,
            graph_mode=parent_config.graph_mode,
            shuffle_seed=parent_config.shuffle_seed,
            seed=parent_config.seed,
            learning_rate=parent_config.learning_rate,
            epochs=int(target_tier.epochs),
            grad_clip=parent_config.grad_clip,
            threads=parent_config.threads,
            device=parent_config.device,
            diagnostic_epochs=target_tier.diagnostic_epochs,
            allowed_learning_rates=resolved_plan.learning_rates,
        ).validate(tier=target_tier, expected_graph_mode=resolved_plan.graph_mode)
        if extending and target_tier is not None
        else parent_config
    )

    restore = ev_engine.RestoreState(
        completed_epoch=int(payload["completed_epoch"]),
        updates=int(payload["updates"]),
        model_state=payload["model_state"],
        optimizer_state=payload["optimizer_state"],
        history=payload["history"],
        scores=payload["scores"],
        update_records=payload["update_records"],
        best=payload["best"],
        random_states=payload["random_states"],
    )

    return {
        "parent_dir": str(directory),
        "parent_run_id": config_doc.get("run_id"),
        "parent_status": status_doc,
        "parent_recovery_sha256": protocol.sha256_file(recovery_path),
        "parent_config": parent_config,
        "effective_config": effective_config,
        "extending": extending,
        "parent_binding": binding,
        "parent_plan": parent_plan,
        "parent_tier": parent_tier,
        "target_tier": target_tier,
        "scale": float(payload["scale"]),
        "data": data,
        "graph_identity": graph_meta,
        "condition": condition,
        "inherited_ledger": bound,
        "inherited_fit_seconds": fit_spent,
        "restore": restore,
    }
