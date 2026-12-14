"""P2-t008-evolvegcn-h-L6-H3-v1 实验计划解析、验证与证据绑定。

本模块不导入 torch、pandas 或 psutil，供运行器与 saved-only 检查共享。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from . import protocol

PLAN_SCHEMA_VERSION = 1
PLAN_FILE_NAME = "plan.json"
PLAN_BLOCK = "plan"

PLAN_FIELDS: Tuple[str, ...] = (
    "schema_version",
    "scientific_version",
    "dataset",
    "mode",
    "model",
    "graph_mode",
    "learning_rates",
    "protocol_documents",
    "tiers",
)
TIER_FIELDS: Tuple[str, ...] = (
    "id",
    "epochs",
    "diagnostic_epochs",
    "tail_start_epoch",
    "tail_end_epoch",
)

MAX_TIER_FITS = 9


class PlanError(protocol.ProtocolError):
    """阶段化实验配置无效或绑定不匹配时抛出。"""


def _require_int(value: Any, label: str, *, minimum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PlanError(f"{label} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise PlanError(f"{label} must be >= {minimum}, got {value}")
    return int(value)


def _require_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PlanError(f"{label} must be a nonempty string, got {value!r}")
    return value.strip()


@dataclass(frozen=True)
class Tier:
    """单个轮数预算档位及其诊断点与末段端点。"""

    id: str
    epochs: int
    diagnostic_epochs: Tuple[int, ...]
    tail_start_epoch: int
    tail_end_epoch: int
    allowed_learning_rates: Tuple[float, ...] = ()

    def validate(self) -> "Tier":
        tier_id = _require_string(self.id, "tier id")
        if tier_id != self.id:
            raise PlanError(f"tier id {self.id!r} must not carry surrounding whitespace")
        epochs = _require_int(self.epochs, f"tier {tier_id} epochs", minimum=1)
        if epochs < protocol.MIN_TARGET_EPOCHS or epochs > protocol.MAX_TARGET_EPOCHS:
            raise PlanError(
                f"tier {tier_id} target epochs must be between {protocol.MIN_TARGET_EPOCHS} "
                f"and {protocol.MAX_TARGET_EPOCHS}, got {epochs}"
            )
        diagnostics = tuple(self.diagnostic_epochs)
        if not diagnostics:
            raise PlanError(f"tier {tier_id} needs at least one diagnostic epoch")
        previous = 0
        for value in diagnostics:
            epoch = _require_int(value, f"tier {tier_id} diagnostic epoch", minimum=1)
            if epoch <= previous:
                raise PlanError(
                    f"tier {tier_id} diagnostic epochs must be strictly increasing, got {list(diagnostics)}"
                )
            if epoch > epochs:
                raise PlanError(
                    f"tier {tier_id} diagnostic epoch {epoch} exceeds its budget {epochs}"
                )
            previous = epoch
        if protocol.COST_SAMPLE_EPOCHS not in diagnostics:
            raise PlanError(
                f"tier {tier_id} diagnostic epochs must include epoch {protocol.COST_SAMPLE_EPOCHS}"
            )
        if diagnostics[-1] != epochs:
            raise PlanError(
                f"tier {tier_id} diagnostic epochs must include the final epoch {epochs}"
            )
        tail_start = _require_int(
            self.tail_start_epoch, f"tier {tier_id} tail_start_epoch", minimum=1
        )
        tail_end = _require_int(
            self.tail_end_epoch, f"tier {tier_id} tail_end_epoch", minimum=1
        )
        if not tail_start < tail_end:
            raise PlanError(
                f"tier {tier_id} tail endpoints need start < end, got {tail_start}/{tail_end}"
            )
        if tail_end != epochs:
            raise PlanError(
                f"tier {tier_id} tail_end_epoch {tail_end} must equal its budget {epochs}"
            )
        if tail_start > int(epochs * 0.8):
            raise PlanError(
                f"tier {tier_id} tail_start_epoch {tail_start} must be <= floor(0.8 * {epochs})"
            )
        if tail_start not in diagnostics:
            raise PlanError(
                f"tier {tier_id} diagnostic epochs must include tail_start_epoch {tail_start}"
            )
        return self

    def to_payload(self) -> Dict[str, Any]:
        return {
            "id": str(self.id),
            "epochs": int(self.epochs),
            "diagnostic_epochs": [int(v) for v in self.diagnostic_epochs],
            "tail_start_epoch": int(self.tail_start_epoch),
            "tail_end_epoch": int(self.tail_end_epoch),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "Tier":
        if not isinstance(payload, Mapping):
            raise PlanError(f"a tier must be a JSON object, got {payload!r}")
        unknown = sorted(set(payload) - set(TIER_FIELDS))
        if unknown:
            raise PlanError(f"unknown tier field(s) {unknown}")
        missing = [name for name in TIER_FIELDS if name not in payload]
        if missing:
            raise PlanError(f"tier is missing required field(s) {missing}")
        diagnostics = payload["diagnostic_epochs"]
        if isinstance(diagnostics, (str, bytes)) or not isinstance(diagnostics, Sequence):
            raise PlanError(
                f"diagnostic_epochs must be a list of integers, got {diagnostics!r}"
            )
        return cls(
            id=payload["id"],
            epochs=payload["epochs"],
            diagnostic_epochs=tuple(diagnostics),
            tail_start_epoch=payload["tail_start_epoch"],
            tail_end_epoch=payload["tail_end_epoch"],
        ).validate()

    @property
    def updates(self) -> int:
        return int(self.epochs) * protocol.UPDATES_PER_EPOCH

    def tail_minimums(self, history: Sequence[Mapping[str, Any]]) -> Tuple[float, float]:
        values = [float(record["validation_MSE"]) for record in history]
        if len(values) < self.tail_start_epoch:
            raise PlanError(
                f"tier {self.id} tail comparison needs {self.tail_start_epoch} epochs"
            )
        return min(values[: self.tail_start_epoch]), min(values[: self.tail_end_epoch])


@dataclass(frozen=True)
class ExperimentPlan:
    """已验证并不可变的阶段化 EvolveGCN-H 实验计划。"""

    schema_version: int
    scientific_version: str
    dataset: str
    mode: str
    model: str
    graph_mode: str
    learning_rates: Tuple[float, ...]
    protocol_documents: Tuple[str, ...]
    tiers: Tuple[Tier, ...]

    def validate(self) -> "ExperimentPlan":
        _require_int(self.schema_version, "schema_version", minimum=1)
        if self.schema_version != PLAN_SCHEMA_VERSION:
            raise PlanError(
                f"unsupported configuration schema version {self.schema_version}; "
                f"expected {PLAN_SCHEMA_VERSION}"
            )
        version = _require_string(self.scientific_version, "scientific_version")
        if version != protocol.SCIENTIFIC_VERSION:
            raise PlanError(
                f"unsupported scientific_version {version!r}; expected {protocol.SCIENTIFIC_VERSION!r}"
            )
        protocol.validate_dataset(self.dataset)
        protocol.validate_mode(self.mode)
        protocol.validate_model(self.model)
        protocol.validate_graph_mode(self.graph_mode)

        rates = tuple(float(value) for value in self.learning_rates)
        if (
            not rates
            or len(rates) != len(set(rates))
            or any(rate not in protocol.LR_CANDIDATES for rate in rates)
        ):
            raise PlanError(
                f"learning_rates must be a nonempty unique subset of {list(protocol.LR_CANDIDATES)}"
            )
        if self.graph_mode == "real" and len(rates) < 2:
            raise PlanError(
                "real graph screening plan requires at least two learning_rates from "
                f"{list(protocol.LR_CANDIDATES)}"
            )
        object.__setattr__(self, "learning_rates", rates)

        if not self.protocol_documents:
            raise PlanError("a plan needs an ordered protocol_documents list")
        seen_docs: set = set()
        for document in self.protocol_documents:
            _require_string(document, "protocol document path")
            if document in seen_docs:
                raise PlanError(f"duplicate protocol document {document!r}")
            seen_docs.add(document)

        if not self.tiers:
            raise PlanError("a plan needs at least one tier")
        tier_ids: set = set()
        previous_budget = 0
        for tier in self.tiers:
            if not isinstance(tier, Tier):
                raise PlanError("tiers must be validated Tier objects")
            tier.validate()
            if tier.id in tier_ids:
                raise PlanError(f"duplicate tier id {tier.id!r}")
            tier_ids.add(tier.id)
            if int(tier.epochs) <= previous_budget:
                raise PlanError(
                    f"tier budgets must be strictly increasing, got {[t.epochs for t in self.tiers]}"
                )
            previous_budget = int(tier.epochs)
            object.__setattr__(tier, "allowed_learning_rates", rates)
        return self

    def snapshot(self) -> Dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "scientific_version": str(self.scientific_version),
            "dataset": str(self.dataset),
            "mode": str(self.mode),
            "model": str(self.model),
            "graph_mode": str(self.graph_mode),
            "learning_rates": [float(v) for v in self.learning_rates],
            "protocol_documents": [str(item) for item in self.protocol_documents],
            "tiers": [tier.to_payload() for tier in self.tiers],
        }

    @property
    def sha256(self) -> str:
        return protocol.content_sha256(self.snapshot())

    def document_paths(self) -> Tuple[Tuple[str, Path], ...]:
        return tuple(
            (document, protocol.resolve_document(document))
            for document in self.protocol_documents
        )

    def protocol_identity(self) -> Dict[str, Any]:
        return protocol.protocol_identity_payload(
            scientific_version=self.scientific_version,
            documents=self.document_paths(),
        )

    def protocol_sha256(self) -> str:
        return protocol.sha256_bytes(
            protocol.canonical_json(self.protocol_identity()).encode("utf-8")
        )

    @property
    def tier_fit_limit(self) -> int:
        # screening 候选复用其胜者作为 seed 0 的 a 轨迹；其余 seed 1,2 a 及 0,1,2 b 为独立拟合。
        return len(self.learning_rates) + 2 * len(protocol.SEEDS) - 1

    def tier(self, tier_id: str) -> Tier:
        for tier in self.tiers:
            if tier.id == str(tier_id):
                return tier
        raise PlanError(
            f"tier {tier_id!r} is not declared by this plan; declared: {[t.id for t in self.tiers]}"
        )

    def tier_index(self, tier_id: str) -> int:
        self.tier(tier_id)
        for index, tier in enumerate(self.tiers):
            if tier.id == str(tier_id):
                return index
        raise PlanError(f"tier {tier_id!r} is not declared")  # pragma: no cover

    def next_tier(self, tier_id: str) -> Optional[Tier]:
        index = self.tier_index(tier_id)
        if index + 1 >= len(self.tiers):
            return None
        return self.tiers[index + 1]

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "ExperimentPlan":
        if not isinstance(payload, Mapping):
            raise PlanError(f"a configuration must be a JSON object, got {payload!r}")
        unknown = sorted(set(payload) - set(PLAN_FIELDS))
        if unknown:
            raise PlanError(f"unknown configuration field(s) {unknown}")
        required = (
            "schema_version",
            "scientific_version",
            "dataset",
            "mode",
            "model",
            "graph_mode",
            "learning_rates",
            "tiers",
        )
        for name in required:
            if name not in payload:
                raise PlanError(f"configuration is missing required field {name!r}")
        tiers_payload = payload["tiers"]
        if isinstance(tiers_payload, (str, bytes)) or not isinstance(tiers_payload, Sequence):
            raise PlanError("tiers must be an ordered list")
        rates_payload = payload["learning_rates"]
        if isinstance(rates_payload, (str, bytes)) or not isinstance(rates_payload, Sequence):
            raise PlanError("learning_rates must be a list")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in rates_payload):
            raise PlanError(f"learning_rates must contain numbers, got {rates_payload!r}")
        declared = payload.get("protocol_documents")
        if declared is not None:
            if isinstance(declared, (str, bytes)) or not isinstance(declared, Sequence):
                raise PlanError("protocol_documents must be an ordered list of paths")
            documents = tuple(_require_string(item, "protocol document") for item in declared)
        else:
            documents = (protocol.P02_T008_EVOLVEGCNH_PROTOCOL_REL,)
        return cls(
            schema_version=payload["schema_version"],
            scientific_version=payload["scientific_version"],
            dataset=payload["dataset"],
            mode=payload["mode"],
            model=payload["model"],
            graph_mode=payload["graph_mode"],
            learning_rates=tuple(float(v) for v in rates_payload),
            protocol_documents=documents,
            tiers=tuple(Tier.from_payload(item) for item in tiers_payload),
        ).validate()

    @classmethod
    def from_snapshot(cls, snapshot: Mapping[str, Any]) -> "ExperimentPlan":
        if not isinstance(snapshot, Mapping):
            raise PlanError("a saved configuration snapshot must be a JSON object")
        unknown = sorted(set(snapshot) - set(PLAN_FIELDS))
        if unknown:
            raise PlanError(f"unknown configuration snapshot field(s) {unknown}")
        missing = [name for name in PLAN_FIELDS if name not in snapshot]
        if missing:
            raise PlanError(f"saved configuration snapshot is missing {missing}")
        return cls.from_payload(snapshot)

    @classmethod
    def load(cls, path: Path) -> "ExperimentPlan":
        target = Path(path)
        if not target.is_file():
            raise PlanError(f"configuration file is missing: {target}")
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise PlanError(f"{target}: configuration is not valid JSON: {exc}") from exc
        return cls.from_payload(payload)


def resolve_request(request: Mapping[str, Any]) -> Optional[List[Any]]:
    snapshot = request.get("plan")
    tier_id = request.get("tier_id") if request.get("tier_id") is not None else request.get("tier")
    if not snapshot:
        if tier_id is not None:
            raise PlanError("a tier id was supplied without a resolved configuration")
        return None
    if isinstance(snapshot, ExperimentPlan):
        resolved = snapshot
    elif isinstance(snapshot, (str, Path)):
        resolved = ExperimentPlan.load(Path(snapshot))
    elif isinstance(snapshot, Mapping):
        resolved = ExperimentPlan.from_snapshot(snapshot)
    else:
        raise PlanError(f"unsupported plan request value: {snapshot!r}")
    if tier_id is None:
        raise PlanError("a staged configuration request must name its selected tier")
    return [resolved, resolved.tier(str(tier_id))]


def require_formal_plan(plan: ExperimentPlan) -> None:
    if plan.scientific_version != protocol.SCIENTIFIC_VERSION:
        raise PlanError(
            f"formal T008 EvolveGCN-H work requires scientific_version "
            f"{protocol.SCIENTIFIC_VERSION!r}, got {plan.scientific_version!r}"
        )
    protocol.require_finalized_protocol(plan.protocol_identity())


def plan_block(plan: ExperimentPlan, tier: Tier) -> Dict[str, Any]:
    identity = plan.protocol_identity()
    return {
        "schema_version": int(plan.schema_version),
        "scientific_version": plan.scientific_version,
        "plan_sha256": plan.sha256,
        "tier_id": tier.id,
        "snapshot": plan.snapshot(),
        "tier": tier.to_payload(),
        "protocol": {
            "sha256": plan.protocol_sha256(),
            "identity": identity,
        },
        "updates": tier.updates,
    }


def snapshot_document(plan: ExperimentPlan, tier: Tier) -> Dict[str, Any]:
    document = plan.snapshot()
    document["selected_tier"] = tier.id
    document["plan_sha256"] = plan.sha256
    return document


def _snapshot_from_document(document: Mapping[str, Any]) -> ExperimentPlan:
    if not isinstance(document, Mapping):
        raise PlanError("the archived configuration snapshot must be a JSON object")
    recorded = document.get("plan_sha256")
    payload = {name: document[name] for name in PLAN_FIELDS if name in document}
    plan = ExperimentPlan.from_snapshot(payload)
    if recorded is not None and recorded != plan.sha256:
        raise PlanError(
            f"the archived configuration snapshot does not match its recorded sha256 ({recorded!r} != {plan.sha256!r})"
        )
    return plan


def verify_plan_binding(
    directory: Path,
    *,
    resolved: Optional[ExperimentPlan] = None,
    tier_id: Optional[str] = None,
    require_plan: bool = False,
) -> Optional[Dict[str, Any]]:
    directory = Path(directory)
    config_path = directory / protocol.RUN_DIRECTORY_FILES["config"]
    if not config_path.is_file():
        raise PlanError(f"{directory}: config.json is missing")
    config_doc = json.loads(config_path.read_text(encoding="utf-8"))
    binding = config_doc.get(PLAN_BLOCK)
    plan_file = directory / PLAN_FILE_NAME
    if binding is None:
        if plan_file.is_file():
            raise PlanError(f"{directory}: {PLAN_FILE_NAME} exists without a config binding")
        if require_plan or resolved is not None:
            raise PlanError(f"{directory}: run directory is missing a bound experiment plan")
        return None
    if not isinstance(binding, Mapping):
        raise PlanError(f"{directory}: plan binding in config.json must be a mapping")
    snapshot_raw = binding.get("snapshot")
    bound_plan = ExperimentPlan.from_snapshot(snapshot_raw)
    if binding.get("plan_sha256") != bound_plan.sha256:
        raise PlanError(f"{directory}: plan_sha256 does not match its snapshot")
    if binding.get("scientific_version") != bound_plan.scientific_version:
        raise PlanError(f"{directory}: scientific_version differs from plan snapshot")
    bound_tier_id = binding.get("tier_id")
    bound_tier = bound_plan.tier(str(bound_tier_id))
    if binding.get("tier") != bound_tier.to_payload():
        raise PlanError(f"{directory}: tier payload differs from resolved plan")
    if plan_file.is_file():
        archived_doc = json.loads(plan_file.read_text(encoding="utf-8"))
        archived_plan = _snapshot_from_document(archived_doc)
        if archived_plan.sha256 != bound_plan.sha256:
            raise PlanError(f"{directory}: {PLAN_FILE_NAME} differs from config.json plan")
        if str(archived_doc.get("selected_tier")) != bound_tier.id:
            raise PlanError(f"{directory}: {PLAN_FILE_NAME} selected_tier mismatch")
    elif config_doc.get("operation") in {"fit", "resume"}:
        raise PlanError(f"{directory}: missing archived {PLAN_FILE_NAME}")

    if resolved is not None:
        if resolved.sha256 != bound_plan.sha256:
            raise PlanError(
                f"{directory}: saved plan {bound_plan.sha256} does not match requested {resolved.sha256}"
            )
    if tier_id is not None and str(tier_id) != bound_tier.id:
        raise PlanError(
            f"{directory}: saved tier {bound_tier.id!r} does not match requested {tier_id!r}"
        )
    protocol_block = binding.get("protocol") or {}
    identity = protocol_block.get("identity")
    expected_identity = bound_plan.protocol_identity()
    if identity != expected_identity:
        raise PlanError(f"{directory}: saved protocol identity differs from bound plan documents")
    return {
        "plan": bound_plan,
        "tier": bound_tier,
        "tier_id": bound_tier.id,
        "plan_sha256": bound_plan.sha256,
        "protocol_identity": expected_identity,
        "protocol_sha256": bound_plan.protocol_sha256(),
    }


def condition_tier_fields(plan: ExperimentPlan, tier: Tier) -> Dict[str, Any]:
    return {
        "plan_sha256": plan.sha256,
        "tier_id": tier.id,
        "tier": tier,
        "scientific_version": plan.scientific_version,
        "document_identities": plan.protocol_identity()["documents"],
    }
