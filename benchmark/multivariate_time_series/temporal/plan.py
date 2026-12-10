"""Structured, validated and frozen staged experiment configuration.

The staged entry resolves one experiment configuration once per public command and
passes the immutable result to training, cost estimation, selection, diagnostics,
recovery, reporting and the saved-only checks.  A configuration declares the
scientific version and its ordered protocol documents, the supported dataset
granularity, mode and model, and an ordered list of tiers.  Every tier declares a
stable ID, an epoch budget, strictly increasing diagnostic epochs and the two tail
endpoints used by the budget-tail gate.

Nothing here imports torch, pandas or psutil: both the fitting entry and the
saved-only checks read the same configuration.

A valid configuration is *not* formal authorization.  Formal `region/count/GRU`
work additionally requires the frozen D045 configuration shipped with this package
and the frozen region protocol document; a syntactically valid configuration (for
example a temporary acceptance configuration for another supported granularity)
confers no formal eligibility.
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
    "protocol_documents",
    "tiers",
)
PARAMETRIC_FIELDS: Tuple[str, ...] = ("learning_rates",)
TIER_FIELDS: Tuple[str, ...] = (
    "id",
    "epochs",
    "diagnostic_epochs",
    "tail_start_epoch",
    "tail_end_epoch",
)

#: The frozen D045 region configuration is a versioned data file of this package.
PLANS_DIRECTORY = Path(__file__).resolve().parent / "plans"
D045_REGION_PLAN_PATH = PLANS_DIRECTORY / "d045-region-v1.json"

#: Normalized SHA-256 of :data:`D045_REGION_PLAN_PATH` (asserted by the tests).
D045_REGION_PLAN_SHA256 = (
    "a0309a4a3cf1d7dba80c326bc104360a8589d6e76fa8cc98c31dd4582129e7f4"
)

#: Maximum number of complete fits a single tier may consume, and the overall
#: follow-up route bound (D045: 4 at 400 epochs plus 7 at 600 epochs).
MAX_TIER_FITS = 7
MAX_FOLLOW_UP_FITS = 11


class PlanError(protocol.ProtocolError):
    """Raised when a staged experiment configuration is invalid."""


def _require_int(value: Any, label: str, *, minimum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PlanError(f"{label} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise PlanError(f"{label} must be >= {minimum}, got {value}")
    return value


def _require_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PlanError(f"{label} must be a nonempty string, got {value!r}")
    return value.strip()


@dataclass(frozen=True)
class Tier:
    """One ordered epoch budget with its diagnostics and tail endpoints."""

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
        if epochs < protocol.COST_SAMPLE_EPOCHS:
            raise PlanError(
                f"tier {tier_id} needs at least {protocol.COST_SAMPLE_EPOCHS} epochs "
                "for the cost sample, got "
                f"{epochs}"
            )
        diagnostics = tuple(self.diagnostic_epochs)
        if not diagnostics:
            raise PlanError(f"tier {tier_id} needs at least one diagnostic epoch")
        previous = 0
        for value in diagnostics:
            epoch = _require_int(value, f"tier {tier_id} diagnostic epoch", minimum=1)
            if epoch <= previous:
                raise PlanError(
                    f"tier {tier_id} diagnostic epochs must be strictly increasing, "
                    f"got {list(diagnostics)}"
                )
            if epoch > epochs:
                raise PlanError(
                    f"tier {tier_id} diagnostic epoch {epoch} exceeds its budget {epochs}"
                )
            previous = epoch
        if diagnostics[-1] != epochs:
            raise PlanError(
                f"tier {tier_id} diagnostic epochs must include the final epoch {epochs}"
            )
        tail_start = _require_int(
            self.tail_start_epoch, f"tier {tier_id} tail start epoch", minimum=1
        )
        tail_end = _require_int(
            self.tail_end_epoch, f"tier {tier_id} tail end epoch", minimum=1
        )
        if not tail_start < tail_end:
            raise PlanError(
                f"tier {tier_id} tail endpoints need start < end, got "
                f"{tail_start}/{tail_end}"
            )
        if tail_end != epochs:
            raise PlanError(
                f"tier {tier_id} tail end epoch {tail_end} must equal its budget {epochs}"
            )
        return self

    def to_payload(self) -> Dict[str, Any]:
        return {
            "id": str(self.id),
            "epochs": int(self.epochs),
            "diagnostic_epochs": [int(value) for value in self.diagnostic_epochs],
            "tail_start_epoch": int(self.tail_start_epoch),
            "tail_end_epoch": int(self.tail_end_epoch),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "Tier":
        if not isinstance(payload, Mapping):
            raise PlanError(f"a tier must be an object, got {payload!r}")
        unknown = sorted(set(payload) - set(TIER_FIELDS))
        if unknown:
            raise PlanError(f"unknown tier field(s) {unknown}")
        missing = [name for name in TIER_FIELDS if name not in payload]
        if missing:
            raise PlanError(f"tier is missing required field(s) {missing}")
        diagnostics = payload["diagnostic_epochs"]
        if isinstance(diagnostics, (str, bytes)) or not isinstance(diagnostics, Sequence):
            raise PlanError(
                "diagnostic_epochs must be a list of integers, got "
                f"{diagnostics!r}"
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
        """Return the minima of validation MSE through the two tail endpoints."""
        values = [float(record["validation_MSE"]) for record in history]
        if len(values) < self.tail_start_epoch:
            raise PlanError(
                f"tier {self.id} tail comparison needs {self.tail_start_epoch} epochs"
            )
        start = min(values[: self.tail_start_epoch])
        end = min(values[: self.tail_end_epoch])
        return start, end


@dataclass(frozen=True)
class ExperimentPlan:
    """One validated, immutable staged experiment configuration."""

    schema_version: int
    scientific_version: str
    dataset: str
    mode: str
    model: str
    protocol_documents: Tuple[str, ...]
    tiers: Tuple[Tier, ...]
    learning_rates: Tuple[float, ...] = ()

    def validate(self) -> "ExperimentPlan":
        _require_int(self.schema_version, "schema_version", minimum=1)
        if self.schema_version != PLAN_SCHEMA_VERSION:
            raise PlanError(
                f"unsupported configuration schema version {self.schema_version}; "
                f"this entry reads {PLAN_SCHEMA_VERSION}"
            )
        version = _require_string(self.scientific_version, "scientific_version")
        if version != self.scientific_version:
            raise PlanError("scientific_version must not carry surrounding whitespace")
        protocol.validate_dataset(self.dataset)
        protocol.validate_mode(self.mode)
        protocol.validate_model(self.model)
        if protocol.is_parametric_version(version):
            expected_model = protocol.PARAMETRIC_PROFILE_MODELS[version]
            label = "v5" if version == protocol.PARAMETRIC_GRU_SCIENTIFIC_VERSION else "v6"
            if (self.dataset not in {"r0", "region", "r1"}
                    or self.mode != "count" or self.model != expected_model):
                raise PlanError(f"{label} plans support only r0/region/r1 count {expected_model}")
            allowed_rates = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
            rates = tuple(float(value) for value in self.learning_rates)
            if not rates or len(rates) != len(set(rates)) or any(rate not in allowed_rates for rate in rates):
                raise PlanError(f"{label} learning rates must be a nonempty unique subset of {list(allowed_rates)}")
            if any(tier.epochs < 200 or tier.epochs > 1200 for tier in self.tiers):
                raise PlanError(f"{label} target epochs must be between 200 and 1200")
            if any(10 not in tier.diagnostic_epochs for tier in self.tiers):
                raise PlanError(f"{label} diagnostic epochs must include epoch 10")
            if any(tier.tail_start_epoch not in tier.diagnostic_epochs for tier in self.tiers):
                raise PlanError(f"{label} diagnostic epochs must include the tail start")
            if any(tier.tail_start_epoch > int(tier.epochs * 0.8) for tier in self.tiers):
                raise PlanError(f"{label} tail start must be at or before floor(0.8 * target_epoch)")
            object.__setattr__(self, "learning_rates", rates)
            for tier in self.tiers:
                object.__setattr__(tier, "allowed_learning_rates", rates)
        elif self.learning_rates:
            raise PlanError("learning_rates is only valid for v5/v6 parametric profiles")
        if not self.protocol_documents:
            raise PlanError("a configuration needs an ordered protocol document list")
        seen: set = set()
        for document in self.protocol_documents:
            _require_string(document, "protocol document path")
            if document in seen:
                raise PlanError(f"duplicate protocol document {document!r}")
            seen.add(document)
        if not self.tiers:
            raise PlanError("a configuration needs at least one tier")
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
                    "tier budgets must be strictly increasing, got "
                    f"{[item.epochs for item in self.tiers]}"
                )
            previous_budget = int(tier.epochs)
        return self

    # -- identity ----------------------------------------------------------
    def snapshot(self) -> Dict[str, Any]:
        """Return the normalized configuration snapshot that is hashed."""
        payload = {
            "schema_version": int(self.schema_version),
            "scientific_version": str(self.scientific_version),
            "dataset": str(self.dataset),
            "mode": str(self.mode),
            "model": str(self.model),
            "protocol_documents": [str(item) for item in self.protocol_documents],
            "tiers": [tier.to_payload() for tier in self.tiers],
        }
        if self.learning_rates:
            payload["learning_rates"] = [float(value) for value in self.learning_rates]
        return payload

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
            pin_inherited=False,
        )

    def protocol_sha256(self) -> str:
        return protocol.sha256_bytes(
            protocol.canonical_json(self.protocol_identity()).encode("utf-8")
        )

    # -- tiers -------------------------------------------------------------
    @property
    def tier_fit_limit(self) -> int:
        if not protocol.is_parametric_version(self.scientific_version):
            return MAX_TIER_FITS
        # Screening supplies the first a run. The other a runs and all b runs
        # start from independent trajectories.
        return len(self.learning_rates) + 2 * len(protocol.SEEDS) - 1

    def tier(self, tier_id: str) -> Tier:
        for tier in self.tiers:
            if tier.id == str(tier_id):
                return tier
        raise PlanError(
            f"tier {tier_id!r} is not declared by this configuration; declared: "
            f"{[item.id for item in self.tiers]}"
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

    def previous_tier(self, tier_id: str) -> Optional[Tier]:
        index = self.tier_index(tier_id)
        if index == 0:
            return None
        return self.tiers[index - 1]

    def is_initial_tier(self, tier_id: str) -> bool:
        return self.tiers[0].id == str(tier_id)

    # -- loading -----------------------------------------------------------
    @classmethod
    def from_payload(
        cls, payload: Mapping[str, Any], *, base: Optional[Path] = None
    ) -> "ExperimentPlan":
        if not isinstance(payload, Mapping):
            raise PlanError(f"a configuration must be a JSON object, got {payload!r}")
        unknown = sorted(set(payload) - set(PLAN_FIELDS) - set(PARAMETRIC_FIELDS))
        if unknown:
            raise PlanError(f"unknown configuration field(s) {unknown}")
        for name in (
            "schema_version",
            "scientific_version",
            "dataset",
            "mode",
            "model",
            "tiers",
        ):
            if name not in payload:
                raise PlanError(f"configuration is missing required field {name!r}")
        tiers_payload = payload["tiers"]
        if isinstance(tiers_payload, (str, bytes)) or not isinstance(
            tiers_payload, Sequence
        ):
            raise PlanError("tiers must be an ordered list")
        declared = payload.get("protocol_documents")
        if declared is not None:
            if isinstance(declared, (str, bytes)) or not isinstance(declared, Sequence):
                raise PlanError("protocol_documents must be an ordered list of paths")
            documents = tuple(_require_string(item, "protocol document") for item in declared)
        else:
            version = payload["scientific_version"]
            documents = tuple(
                relative
                for relative, _ in protocol.documents_for(str(version))
            )
        learning_rates = payload.get("learning_rates", ())
        if isinstance(learning_rates, (str, bytes)) or not isinstance(learning_rates, Sequence):
            raise PlanError("learning_rates must be a list")
        plan = cls(
            schema_version=payload["schema_version"],
            scientific_version=payload["scientific_version"],
            dataset=payload["dataset"],
            mode=payload["mode"],
            model=payload["model"],
            protocol_documents=documents,
            tiers=tuple(Tier.from_payload(item) for item in tiers_payload),
            learning_rates=tuple(float(value) for value in learning_rates),
        ).validate()
        return plan

    @classmethod
    def from_snapshot(cls, snapshot: Mapping[str, Any]) -> "ExperimentPlan":
        """Read a normalized snapshot exactly as it was archived."""
        if not isinstance(snapshot, Mapping):
            raise PlanError("a saved configuration snapshot must be a JSON object")
        unknown = sorted(set(snapshot) - set(PLAN_FIELDS) - set(PARAMETRIC_FIELDS))
        if unknown:
            raise PlanError(f"unknown configuration snapshot field(s) {unknown}")
        missing = [name for name in PLAN_FIELDS if name not in snapshot]
        if missing:
            raise PlanError(f"saved configuration snapshot is missing {missing}")
        return cls(
            schema_version=snapshot["schema_version"],
            scientific_version=snapshot["scientific_version"],
            dataset=snapshot["dataset"],
            mode=snapshot["mode"],
            model=snapshot["model"],
            protocol_documents=tuple(snapshot["protocol_documents"]),
            tiers=tuple(Tier.from_payload(item) for item in snapshot["tiers"]),
            learning_rates=tuple(float(value) for value in snapshot.get("learning_rates", ())),
        ).validate()

    @classmethod
    def load(
        cls, path: Path, *, base: Optional[Path] = None
    ) -> "ExperimentPlan":
        resources_path = Path(path)
        if not resources_path.is_file():
            raise PlanError(f"configuration file is missing: {resources_path}")
        try:
            payload = json.loads(resources_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise PlanError(
                f"{resources_path}: configuration is not valid JSON: {exc}"
            ) from exc
        return cls.from_payload(payload, base=base)


def resolve_request(request: Mapping[str, Any]) -> Optional[List[Any]]:
    """Return ``[plan, tier]`` when a command request carries a configuration."""
    snapshot = request.get("plan")
    if not snapshot:
        if request.get("tier_id") is not None:
            raise PlanError(
                "a tier id was supplied without a resolved configuration"
            )
        return None
    resolved = ExperimentPlan.from_snapshot(snapshot)
    tier_id = request.get("tier_id")
    if tier_id is None:
        raise PlanError(
            "a staged configuration request must name its selected tier"
        )
    return [resolved, resolved.tier(str(tier_id))]


# -- frozen D045 region configuration --------------------------------------
def frozen_region_plan() -> ExperimentPlan:
    return ExperimentPlan.load(D045_REGION_PLAN_PATH)


def is_frozen_region_plan(plan: ExperimentPlan) -> bool:
    return plan.sha256 == D045_REGION_PLAN_SHA256


def require_formal_region_plan(plan: ExperimentPlan) -> None:
    """Formal region work requires exactly the frozen D045 configuration."""
    if protocol.is_parametric_version(plan.scientific_version):
        protocol.require_finalized_parametric_protocol(
            plan.scientific_version, plan.protocol_identity()
        )
        return
    if plan.scientific_version != protocol.REGION_SCIENTIFIC_VERSION:
        raise PlanError(
            "formal region work requires scientific version "
            f"{protocol.REGION_SCIENTIFIC_VERSION!r}, got "
            f"{plan.scientific_version!r}"
        )
    if (plan.dataset, plan.mode, plan.model) != ("region", "count", "GRU"):
        raise PlanError(
            "formal region work is restricted to dataset region, mode count and "
            "model GRU"
        )
    if plan.sha256 != D045_REGION_PLAN_SHA256:
        raise PlanError(
            "formal region work requires the frozen D045 configuration "
            f"(sha256 {D045_REGION_PLAN_SHA256}); supplied configuration hashes to "
            f"{plan.sha256}"
        )
    expected_tiers = [("400", 400), ("600", 600)]
    actual_tiers = [(tier.id, tier.epochs) for tier in plan.tiers]
    if actual_tiers != expected_tiers:
        raise PlanError(
            f"formal region work requires tier order {expected_tiers}, got "
            f"{actual_tiers}"
        )
    protocol.require_finalized_region_protocol(plan.sha256, plan.protocol_identity())


# -- evidence binding -------------------------------------------------------
def plan_block(plan: ExperimentPlan, tier: Tier) -> Dict[str, Any]:
    """Return the immutable binding recorded with one tier's evidence."""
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
    """Return the archived normalized snapshot plus the selected tier identity."""
    document = plan.snapshot()
    document["selected_tier"] = tier.id
    document["plan_sha256"] = plan.sha256
    return document


def _snapshot_from_document(document: Mapping[str, Any]) -> ExperimentPlan:
    if not isinstance(document, Mapping):
        raise PlanError("the archived configuration snapshot must be a JSON object")
    recorded = document.get("plan_sha256")
    payload = {
        name: document[name]
        for name in (*PLAN_FIELDS, *PARAMETRIC_FIELDS)
        if name in document
    }
    plan = ExperimentPlan.from_snapshot(payload)
    if recorded is not None and recorded != plan.sha256:
        raise PlanError(
            "the archived configuration snapshot does not match its recorded "
            f"sha256 ({recorded!r} != {plan.sha256!r})"
        )
    return plan


def verify_plan_binding(
    directory: Path,
    *,
    resolved: Optional[ExperimentPlan] = None,
    tier_id: Optional[str] = None,
    require_plan: bool = False,
) -> Optional[Dict[str, Any]]:
    """Verify one run directory's saved configuration snapshot and tier binding.

    Missing, tampered or incompatible snapshots are rejected even when the
    supplied path, run scores or epoch counts match.  ``None`` is returned only
    when the directory carries no configuration block and no configuration is
    required (an original r0 v3 artifact).
    """
    directory = Path(directory)
    config_path = directory / protocol.RUN_DIRECTORY_FILES["config"]
    if not config_path.is_file():
        raise PlanError(f"{directory}: config.json is missing")
    config_doc = json.loads(config_path.read_text(encoding="utf-8"))
    block = config_doc.get(PLAN_BLOCK)
    if block is None:
        if require_plan or resolved is not None:
            raise PlanError(
                f"{directory} carries no staged configuration binding; a configured "
                "stage cannot consume it"
            )
        return None
    if not isinstance(block, Mapping):
        raise PlanError(f"{directory}: the saved configuration binding is malformed")
    snapshot_path = directory / PLAN_FILE_NAME
    if not snapshot_path.is_file():
        raise PlanError(
            f"{directory}: the archived configuration snapshot {PLAN_FILE_NAME} is "
            "missing"
        )
    document = json.loads(snapshot_path.read_text(encoding="utf-8"))
    archived = _snapshot_from_document(document)
    if archived.snapshot() != block.get("snapshot"):
        raise PlanError(
            f"{directory}: the archived configuration snapshot differs from the one "
            "bound to the artifact"
        )
    if archived.sha256 != block.get("plan_sha256"):
        raise PlanError(
            f"{directory}: the configuration hash does not match the bound hash"
        )
    protocol_block = block.get("protocol") or {}
    identity = protocol_block.get("identity")
    if identity != archived.protocol_identity():
        raise PlanError(
            f"{directory}: the bound protocol document identities do not match the "
            "archived configuration"
        )
    if protocol_block.get("sha256") != archived.protocol_sha256():
        raise PlanError(
            f"{directory}: the bound protocol lineage hash is invalid"
        )
    saved_tier = str(block.get("tier_id"))
    tier = archived.tier(saved_tier)
    if tier.to_payload() != block.get("tier"):
        raise PlanError(f"{directory}: the bound tier identity is inconsistent")
    if resolved is not None and resolved.sha256 != archived.sha256:
        raise PlanError(
            f"{directory} was produced by configuration {archived.sha256}; the current "
            f"command resolved {resolved.sha256}. A changed configuration, even at the "
            "same path, is not the saved plan"
        )
    if tier_id is not None and str(tier_id) != saved_tier:
        raise PlanError(
            f"{directory} carries tier {saved_tier!r}; the requested tier is "
            f"{tier_id!r}"
        )
    return {
        "plan": archived,
        "tier": tier,
        "tier_id": saved_tier,
        "plan_sha256": archived.sha256,
        "protocol_identity": identity,
        "protocol_sha256": protocol_block.get("sha256"),
        "block": dict(block),
        "document": document,
    }


def condition_tier_fields(
    plan: ExperimentPlan, tier: Tier
) -> Dict[str, Any]:
    """Return the keyword arguments that bind a condition to a plan tier."""
    return {
        "plan_sha256": plan.sha256,
        "tier_id": tier.id,
        "tier": tier,
        "scientific_version": plan.scientific_version,
        "document_identities": plan.protocol_identity()["documents"],
    }
