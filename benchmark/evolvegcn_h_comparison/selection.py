"""冻结学习率筛选与 ``0/a`` 复用绑定模块。

规则：
1. 读取同配置下已完成的 ``seed 0`` 候选轨迹（支持 `{1e-3, 3e-3, 1e-2}` 多学习率筛选
   或对照组单学习率绑定）；
2. 强制核对所有候选轨迹的数据集、模式、模型、``graph_mode``、``shuffle_seed``、源/执行图与
   覆盖掩码哈希、协议绑定、计划快照与档位一致，严禁跨条件混选；
3. 若提供 ``--reference-selection``（例如 ``no_edge`` / ``shuffled`` 对照组引用 ``real``
   组已冻结的 ``selection.json``），强制校验对照候选唯一学习率精确等于基准选定学习率；
4. 按**验证集原始单位 MSE 最低**选取冠军，精确平局时**取较小学习率**，并将冠军链接为
   ``winner_as_a``（复用为 ``seed 0 / a``）；全程绝不读取测试窗口标签或重训。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from . import artifacts, plan as ev_plan, protocol, resources


class SelectionError(protocol.ProtocolError):
    """当候选轨迹不完整、跨条件混合或违反对照组学习率锁定时抛出。"""


@dataclass(frozen=True)
class Candidate:
    learning_rate: float
    run_id: str
    run_dir: str
    status: str
    validation_mse: Optional[float]
    validation_mae: Optional[float]
    selected_epoch: Optional[int]
    seed: int
    model: str
    dataset: str
    mode: str
    graph_mode: str
    shuffle_seed: Optional[int]
    purpose: str
    config: Dict[str, Any]
    roles: Dict[str, Any]
    condition_id: Optional[str]
    data_sha256: Optional[str]
    keys_sha256: Optional[str]
    source_edges_sha256: Optional[str]
    exec_edges_sha256: Optional[str]
    coverage_sha256: Optional[str]
    protocol_sha256: Optional[str]
    run_sha256: Optional[str]
    message: Optional[str] = None
    protocol_controls_complete: bool = True
    scientific_version: str = protocol.SCIENTIFIC_VERSION
    plan_sha256: Optional[str] = None
    tier_id: Optional[str] = None
    tier: Optional[Dict[str, Any]] = None
    continuation: bool = False
    parent_target_epoch: Optional[int] = None
    allowed_learning_rates: Tuple[float, ...] = ()

    def payload(self) -> Dict[str, Any]:
        return {
            "learning_rate": float(self.learning_rate),
            "run_id": self.run_id,
            "run_dir": self.run_dir,
            "status": self.status,
            "validation_MSE": self.validation_mse,
            "validation_MAE": self.validation_mae,
            "selected_epoch": self.selected_epoch,
            "seed": int(self.seed),
            "model": self.model,
            "dataset": self.dataset,
            "mode": self.mode,
            "graph_mode": self.graph_mode,
            "shuffle_seed": self.shuffle_seed,
            "purpose": self.purpose,
            "config": dict(self.config),
            "roles": dict(self.roles),
            "condition_id": self.condition_id,
            "data_sha256": self.data_sha256,
            "keys_sha256": self.keys_sha256,
            "source_edges_sha256": self.source_edges_sha256,
            "exec_edges_sha256": self.exec_edges_sha256,
            "coverage_sha256": self.coverage_sha256,
            "protocol_sha256": self.protocol_sha256,
            "run_sha256": self.run_sha256,
            "message": self.message,
            "protocol_controls_complete": self.protocol_controls_complete,
            "scientific_version": self.scientific_version,
            "plan_sha256": self.plan_sha256,
            "tier_id": self.tier_id,
            "tier": self.tier,
            "continuation": self.continuation,
            "parent_target_epoch": self.parent_target_epoch,
            "allowed_learning_rates": list(self.allowed_learning_rates),
        }


def _read_optional_json(path: Path) -> Any:
    resources.check_stage_budget()
    target = Path(path)
    if not target.is_file():
        return None
    return artifacts.read_json(target)


def load_candidate(run_dir: Path) -> Candidate:
    directory = Path(run_dir)
    if not directory.is_dir():
        raise SelectionError(f"candidate run directory does not exist: {directory}")
    config_doc = _read_optional_json(directory / "config.json")
    status_doc = _read_optional_json(directory / "status.json")
    provenance = _read_optional_json(directory / "provenance.json")
    metrics_doc = _read_optional_json(directory / "metrics.json")
    if not isinstance(config_doc, dict) or not isinstance(status_doc, dict) or not isinstance(provenance, dict):
        raise SelectionError(f"{directory}: incomplete run metadata (missing config/status/provenance)")

    binding = ev_plan.verify_plan_binding(directory)
    if binding is None:
        raise SelectionError(f"{directory}: candidate run is missing plan binding")
    resolved_plan = binding["plan"]
    tier = binding["tier"]

    if config_doc.get("operation") not in {"fit", "resume"}:
        raise SelectionError(f"{directory}: expected fit or resume operation, got {config_doc.get('operation')!r}")
    if (provenance.get("protocol") or {}).get("sha256") != binding["protocol_sha256"]:
        raise SelectionError(f"{directory}: protocol SHA256 mismatch with plan binding")
    protocol.validate_protocol_identity(
        provenance,
        scientific_version=resolved_plan.scientific_version,
        identity=binding["protocol_identity"],
    )

    fit_config = protocol.FitConfig.from_payload(
        config_doc["config"],
        tier=tier,
        allowed_learning_rates=resolved_plan.learning_rates,
        expected_graph_mode=resolved_plan.graph_mode,
    )
    roles = dict(config_doc.get("roles") or {})
    controls = dict(config_doc.get("protocol_controls") or {})
    complete_controls = controls.get("complete") is True and not fit_config.deviations(tier=tier)
    data_meta = dict(provenance.get("data") or {})
    graph_meta = dict(provenance.get("graph") or {})
    condition = dict(config_doc.get("condition") or {})
    val_metrics = ((metrics_doc or {}).get("validation") or {}).get("best") or {}
    best_manifest = ((metrics_doc or {}).get("best")) or {}

    return Candidate(
        learning_rate=float(fit_config.learning_rate),
        run_id=str(config_doc.get("run_id") or directory.name),
        run_dir=str(directory.resolve()),
        status=str(status_doc.get("state") or "unknown"),
        validation_mse=None if val_metrics.get("MSE") is None else float(val_metrics["MSE"]),
        validation_mae=None if val_metrics.get("MAE") is None else float(val_metrics["MAE"]),
        selected_epoch=None if best_manifest.get("epoch") is None else int(best_manifest["epoch"]),
        seed=int(fit_config.seed),
        model=fit_config.model,
        dataset=str(config_doc.get("dataset")),
        mode=str(config_doc.get("mode")),
        graph_mode=fit_config.graph_mode,
        shuffle_seed=fit_config.shuffle_seed,
        purpose=str(config_doc.get("purpose")),
        config=fit_config.to_payload(),
        roles=roles,
        condition_id=condition.get("condition_id"),
        data_sha256=data_meta.get("source_sha256"),
        keys_sha256=data_meta.get("node_keys_sha256"),
        source_edges_sha256=graph_meta.get("source_edges_sha256"),
        exec_edges_sha256=graph_meta.get("exec_edges_sha256"),
        coverage_sha256=graph_meta.get("coverage_sha256"),
        protocol_sha256=(provenance.get("protocol") or {}).get("sha256"),
        run_sha256=protocol.content_sha256(
            {
                "config": config_doc,
                "status": status_doc,
                "provenance": provenance,
            }
        ),
        message=status_doc.get("message"),
        protocol_controls_complete=complete_controls,
        scientific_version=resolved_plan.scientific_version,
        plan_sha256=binding["plan_sha256"],
        tier_id=tier.id,
        tier=tier.to_payload(),
        continuation=bool(config_doc.get("parent_run_id")),
        parent_target_epoch=(config_doc.get("parent_target_epoch")),
        allowed_learning_rates=resolved_plan.learning_rates,
    )


def _validate_candidates(
    candidates: Sequence[Candidate],
    *,
    reference_selection: Optional[Mapping[str, Any]] = None,
) -> None:
    if not candidates:
        raise SelectionError("select requires at least one candidate run directory")
    first = candidates[0]
    seen_lrs = set()
    for cand in candidates:
        if cand.status != "completed":
            raise SelectionError(
                f"{cand.run_id}: candidate status is {cand.status!r}, must be 'completed'"
            )
        if not cand.protocol_controls_complete:
            raise SelectionError(
                f"{cand.run_id}: candidate does not carry complete protocol controls"
            )
        if cand.seed != 0:
            raise SelectionError(
                f"{cand.run_id}: learning-rate selection requires seed 0, got seed {cand.seed}"
            )
        if cand.validation_mse is None:
            raise SelectionError(f"{cand.run_id}: missing validation MSE")
        if cand.learning_rate in seen_lrs:
            raise SelectionError(
                f"duplicate candidate learning rate {cand.learning_rate}"
            )
        seen_lrs.add(cand.learning_rate)

        for field in (
            "dataset",
            "mode",
            "model",
            "graph_mode",
            "shuffle_seed",
            "data_sha256",
            "keys_sha256",
            "source_edges_sha256",
            "exec_edges_sha256",
            "coverage_sha256",
            "protocol_sha256",
            "plan_sha256",
            "tier_id",
        ):
            if getattr(cand, field) != getattr(first, field):
                raise SelectionError(
                    f"candidate {cand.run_id} differs on {field}: "
                    f"{getattr(cand, field)!r} != {getattr(first, field)!r}"
                )

    expected_rates = set(first.allowed_learning_rates)
    if seen_lrs != expected_rates:
        raise SelectionError(
            f"candidate learning rates {sorted(seen_lrs)} do not cover planned "
            f"learning_rates {sorted(expected_rates)}"
        )

    if reference_selection is not None:
        ref_lr = reference_selection.get("selected_learning_rate")
        if ref_lr is None:
            raise SelectionError("reference selection lacks selected_learning_rate")
        if len(expected_rates) != 1 or float(first.learning_rate) != float(ref_lr):
            raise SelectionError(
                f"{first.graph_mode} control learning rate(s) {sorted(expected_rates)} "
                f"must equal frozen real selection learning_rate={float(ref_lr)}"
            )
        for field in ("dataset", "mode", "data_sha256", "keys_sha256", "protocol_sha256"):
            if getattr(first, field) != reference_selection.get(field):
                raise SelectionError(
                    f"control selection {field}={getattr(first, field)!r} differs from "
                    f"reference selection {reference_selection.get(field)!r}"
                )


def build_selection_payload(
    candidate_dirs: Sequence[Path],
    *,
    reference_selection: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    candidates = [load_candidate(Path(path)) for path in candidate_dirs]
    _validate_candidates(candidates, reference_selection=reference_selection)

    # 验证集原始单位 MSE 最低获胜；精确平局选较小学习率
    ordered = sorted(
        candidates,
        key=lambda item: (float(item.validation_mse), float(item.learning_rate)),
    )
    winner = ordered[0]
    first = candidates[0]
    payload: Dict[str, Any] = {
        "scientific_version": first.scientific_version,
        "artifact_format_version": protocol.ARTIFACT_FORMAT_VERSION,
        "selection_metric": "validation original-unit MSE",
        "tie_break": "smaller learning_rate on an exact tie",
        "test_labels_used": False,
        "dataset": first.dataset,
        "mode": first.mode,
        "model": first.model,
        "graph_mode": first.graph_mode,
        "shuffle_seed": first.shuffle_seed,
        "seed": 0,
        "plan_sha256": first.plan_sha256,
        "tier_id": first.tier_id,
        "tier": first.tier,
        "data_sha256": first.data_sha256,
        "keys_sha256": first.keys_sha256,
        "source_edges_sha256": first.source_edges_sha256,
        "exec_edges_sha256": first.exec_edges_sha256,
        "coverage_sha256": first.coverage_sha256,
        "protocol_sha256": first.protocol_sha256,
        "selected_learning_rate": float(winner.learning_rate),
        "selected_candidate": winner.payload(),
        "winner_as_a": {
            "seed": 0,
            "repeat_role": "a",
            "run_id": winner.run_id,
            "run_dir": winner.run_dir,
            "condition_id": winner.condition_id,
            "learning_rate": float(winner.learning_rate),
            "validation_MSE": winner.validation_mse,
            "validation_MAE": winner.validation_mae,
            "selected_epoch": winner.selected_epoch,
            "run_sha256": winner.run_sha256,
        },
        "candidates": [cand.payload() for cand in sorted(candidates, key=lambda c: c.learning_rate)],
        "reference_selection_bound": None
        if reference_selection is None
        else {
            "graph_mode": reference_selection.get("graph_mode"),
            "selected_learning_rate": reference_selection.get("selected_learning_rate"),
            "selection_sha256": reference_selection.get("selection_sha256"),
        },
    }
    payload["selection_sha256"] = protocol.content_sha256(payload)
    return payload
