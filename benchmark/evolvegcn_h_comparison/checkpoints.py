"""格式 v2 检查点序列化、不可变最佳权重发布与原子级可恢复状态持久化。

所有检查点均以格式 v2 字典通过 ``torch.save`` 落盘（绝不序列化模型类对象），并在
payload 中显式绑定协议版本、配置快照、数据键与图身份（含 ``graph_mode``、
``shuffle_seed``、``source_edges_sha256``、``exec_edges_sha256``、``coverage_sha256``）
及 CUDA/CPU 随机数状态。
"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import Any, Dict, Mapping, Optional, Sequence

import torch

from . import model as ev_model
from . import protocol

BEST_KIND = "best"
LAST_KIND = "last"


def _base(
    kind: str,
    config: protocol.FitConfig,
    scientific_version: str = protocol.SCIENTIFIC_VERSION,
    plan: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "artifact_format_version": protocol.ARTIFACT_FORMAT_VERSION,
        "scientific_version": scientific_version,
        "protocol_identity": protocol.protocol_identity_payload(),
        "kind": kind,
        "config": config.to_payload(),
    }
    if plan is not None:
        payload["scientific_version"] = plan["scientific_version"]
        payload["protocol_identity"] = plan["protocol"]["identity"]
        payload["plan"] = dict(plan)
    return payload


def _validate_identity(payload: Mapping[str, Any], *, artifact: str) -> None:
    plan = payload.get("plan")
    if plan:
        expected = (plan.get("protocol") or {}).get("identity")
        if payload.get("scientific_version") != plan.get("scientific_version"):
            raise protocol.ProtocolError(
                f"{artifact} claims a scientific version differing from its staged plan"
            )
        if payload.get("protocol_identity") != expected:
            raise protocol.ProtocolError(
                f"{artifact} is missing or has changed ordered protocol identities"
            )
        return
    if payload.get("scientific_version") != protocol.SCIENTIFIC_VERSION:
        raise protocol.ProtocolError(
            f"{artifact} uses scientific version {payload.get('scientific_version')!r}, "
            f"expected {protocol.SCIENTIFIC_VERSION!r}"
        )
    if payload.get("protocol_identity") != protocol.protocol_identity_payload():
        raise protocol.ProtocolError(
            f"{artifact} is missing or has changed protocol identity"
        )


def _saved_config_bounds(
    config: protocol.FitConfig, learning_rates: Sequence[float]
) -> Any:
    class _Bounds:
        id = "saved"
        epochs = int(config.epochs)
        diagnostic_epochs = tuple(int(v) for v in config.diagnostic_epochs)
        tail_start_epoch = 1
        tail_end_epoch = int(config.epochs)
        allowed_learning_rates = tuple(float(v) for v in learning_rates)

    return _Bounds()


def best_payload(
    config: protocol.FitConfig,
    *,
    best: Mapping[str, Any],
    model_state: Mapping[str, torch.Tensor],
    optimizer_state: Mapping[str, Any],
    scale: float,
    condition: Optional[Mapping[str, Any]] = None,
    graph_identity: Optional[Mapping[str, Any]] = None,
    parameter_report: Optional[Mapping[str, Any]] = None,
    plan: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    payload = _base(BEST_KIND, config, plan=plan)
    payload.update(
        {
            "manifest": dict(best),
            "model_state": {
                name: tensor.detach().to("cpu", dtype=torch.float32).clone()
                for name, tensor in model_state.items()
            },
            "optimizer_state": ev_model.deepcopy_state(optimizer_state),
            "scale": float(scale),
            "condition": dict(condition) if condition is not None else None,
            "graph_identity": dict(graph_identity) if graph_identity is not None else None,
            "parameter_report": dict(parameter_report) if parameter_report is not None else None,
        }
    )
    return payload


def last_payload(
    config: protocol.FitConfig,
    *,
    completed_epoch: int,
    updates: int,
    model_state: Mapping[str, torch.Tensor],
    optimizer_state: Mapping[str, Any],
    scale: float,
    history: Sequence[Mapping[str, Any]],
    scores: Mapping[str, Any],
    update_records: Sequence[Mapping[str, Any]],
    best: Optional[Mapping[str, Any]],
    best_model_state: Optional[Mapping[str, torch.Tensor]],
    best_optimizer_state: Optional[Mapping[str, Any]],
    random_states: Mapping[str, Any],
    data: Mapping[str, Any],
    graph_identity: Mapping[str, Any],
    condition: Mapping[str, Any],
    execution: Optional[Mapping[str, Any]] = None,
    ledger: Optional[Mapping[str, Any]] = None,
    plan: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    payload = _base(LAST_KIND, config, plan=plan)
    payload.update(
        {
            "completed_epoch": int(completed_epoch),
            "updates": int(updates),
            "model_state": {
                name: tensor.detach().to("cpu", dtype=torch.float32).clone()
                for name, tensor in model_state.items()
            },
            "optimizer_state": ev_model.deepcopy_state(optimizer_state),
            "scale": float(scale),
            "history": [dict(record) for record in history],
            "scores": dict(scores),
            "update_records": [dict(record) for record in update_records],
            "best": None
            if best is None
            else {
                **dict(best),
                "model_state": {
                    name: tensor.detach().to("cpu", dtype=torch.float32).clone()
                    for name, tensor in (best_model_state or {}).items()
                },
                "optimizer_state": ev_model.deepcopy_state(best_optimizer_state or {}),
            },
            "random_states": dict(random_states),
            "data": dict(data),
            "graph_identity": dict(graph_identity),
            "condition": dict(condition),
            "execution": dict(execution) if execution is not None else None,
            "ledger": dict(ledger) if ledger is not None else None,
        }
    )
    return payload


def save_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            torch.save(dict(payload), handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def save_best(path: Path, payload: Mapping[str, Any]) -> None:
    target = Path(path)
    if target.exists():
        raise protocol.ProtocolError(
            f"refusing to overwrite existing immutable best checkpoint {target}"
        )
    save_atomic(target, payload)


def _load_payload(path: Path, expected_kind: str) -> Dict[str, Any]:
    target = Path(path)
    if not target.is_file():
        raise protocol.ProtocolError(f"missing {expected_kind} checkpoint: {target}")
    try:
        payload = torch.load(target, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise protocol.ProtocolError(
            f"corrupt {expected_kind} checkpoint {target}: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise protocol.ProtocolError(
            f"{expected_kind} checkpoint {target} is not a mapping payload"
        )
    if payload.get("artifact_format_version") != protocol.ARTIFACT_FORMAT_VERSION:
        raise protocol.ProtocolError(
            f"{expected_kind} checkpoint {target} has format version "
            f"{payload.get('artifact_format_version')!r}, expected {protocol.ARTIFACT_FORMAT_VERSION}"
        )
    _validate_identity(payload, artifact=f"{expected_kind} checkpoint")
    if payload.get("kind") != expected_kind:
        raise protocol.ProtocolError(
            f"{expected_kind} checkpoint {target} has kind {payload.get('kind')!r}"
        )
    config_payload = payload.get("config")
    if not isinstance(config_payload, dict):
        raise protocol.ProtocolError(f"{expected_kind} checkpoint {target} lacks config")
    lr = float(config_payload.get("learning_rate", 1e-3))
    plan_rates = ((payload.get("plan") or {}).get("learning_rates")) or [lr]
    draft = protocol.FitConfig(
        model=str(config_payload.get("model", "EvolveGCNH")),
        graph_mode=str(config_payload.get("graph_mode", "real")),
        shuffle_seed=config_payload.get("shuffle_seed"),
        seed=int(config_payload.get("seed", 0)),
        learning_rate=lr,
        epochs=int(config_payload.get("epochs", protocol.DEFAULT_EPOCHS)),
        grad_clip=float(config_payload.get("grad_clip", protocol.GRAD_CLIP_NORM)),
        threads=int(config_payload.get("threads", 1)),
        device=str(config_payload.get("device", "cpu")),
        diagnostic_epochs=tuple(int(v) for v in config_payload.get("diagnostic_epochs", ())),
    )
    protocol.FitConfig.from_payload(
        config_payload,
        tier=_saved_config_bounds(draft, plan_rates),
        allowed_learning_rates=plan_rates,
        expected_graph_mode=draft.graph_mode,
    )
    return payload


def load_best(path: Path) -> Dict[str, Any]:
    payload = _load_payload(path, BEST_KIND)
    if not isinstance(payload.get("model_state"), dict) or not payload["model_state"]:
        raise protocol.ProtocolError(f"best checkpoint {path} has empty model_state")
    if float(payload.get("scale", 0.0)) <= 0:
        raise protocol.ProtocolError(f"best checkpoint {path} has invalid scale")
    manifest = payload.get("manifest")
    if not isinstance(manifest, dict) or "epoch" not in manifest or "validation" not in manifest:
        raise protocol.ProtocolError(f"best checkpoint {path} lacks selection manifest")
    return payload


def load_last(path: Path) -> Dict[str, Any]:
    payload = _load_payload(path, LAST_KIND)
    if not isinstance(payload.get("model_state"), dict) or not payload["model_state"]:
        raise protocol.ProtocolError(f"last recovery checkpoint {path} has empty model_state")
    if not isinstance(payload.get("optimizer_state"), dict):
        raise protocol.ProtocolError(f"last recovery checkpoint {path} lacks optimizer_state")
    if int(payload.get("completed_epoch", 0)) < 1:
        raise protocol.ProtocolError(
            f"last recovery checkpoint {path} has no completed epochs"
        )
    if not isinstance(payload.get("random_states"), dict):
        raise protocol.ProtocolError(
            f"last recovery checkpoint {path} lacks RNG states"
        )
    if not isinstance(payload.get("graph_identity"), dict):
        raise protocol.ProtocolError(
            f"last recovery checkpoint {path} lacks graph_identity"
        )
    return payload
