"""Dedicated T007 cost ledger, ten-epoch samples and admission arithmetic.

The ledger is intentionally separate from every previous T006/T001 account.  A
segment is charged at most once by its execution id, so a retried checkpoint
write cannot double-bill the sample or the resumed work.  Projection follows the
T007 protocol: ``T10 + 2 * (target_epochs - 10) * t`` with ``t`` the median of
the complete epochs 6..10, then a 30% reserve on the *remaining* fits, checked
against the 60-minute single-trajectory line, the per-granularity cap and the
124-hour cumulative cap.
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from . import protocol

__all__ = [
    "Ledger",
    "second_sample",
    "project_fit_seconds",
    "sample_record",
    "assess_admission",
    "expected_conditions",
]


def project_fit_seconds(t10: float, steady_median: float, target_epochs: int) -> float:
    if target_epochs < protocol.COST_LIMITS["sample_epochs"]:
        raise protocol.ProtocolError("target epochs cannot precede the ten-epoch sample")
    return float(t10) + 2.0 * float(target_epochs - protocol.COST_LIMITS["sample_epochs"]) * float(
        steady_median
    )


def second_sample(epoch_seconds: Mapping[Any, float]) -> float:
    """Median complete-epoch time over epochs 6..10."""
    values = []
    for epoch in protocol.COST_LIMITS["steady_state_epochs"]:
        if epoch not in epoch_seconds:
            raise protocol.ProtocolError(f"sample is missing epoch {epoch}")
        values.append(float(epoch_seconds[epoch]))
    return float(statistics.median(values))


def sample_record(
    *,
    condition: protocol.Condition,
    t10: float,
    epoch_seconds: Mapping[Any, float],
    checkpoint: str,
    target_epochs: Optional[int] = None,
) -> Dict[str, Any]:
    steady = second_sample(epoch_seconds)
    target = int(condition.epochs if target_epochs is None else target_epochs)
    projection = project_fit_seconds(t10, steady, target)
    return {
        "kind": "t007-cost-sample",
        "condition": condition.identity_payload(),
        "condition_slug": condition.slug(),
        "T10": float(t10),
        "epoch_seconds": {str(int(epoch)): float(value) for epoch, value in epoch_seconds.items()},
        "steady_state_median_6_10": steady,
        "target_epochs": target,
        "projected_fit_seconds": projection,
        "resume_checkpoint": checkpoint,
        "resume_epoch": int(protocol.COST_LIMITS["sample_epochs"]),
        "within_sample_limit": bool(t10 <= protocol.COST_LIMITS["sample_seconds"]),
        "within_single_limit": bool(projection <= protocol.COST_LIMITS["fit_seconds"]),
    }


@dataclass
class Ledger:
    """A JSON ledger whose segment ids make charges idempotent."""

    path: Optional[Path] = None
    data: Dict[str, Any] = field(
        default_factory=lambda: {
            "kind": "t007-ledger",
            "scientific_version": protocol.SCIENTIFIC_VERSION,
            "segments": {},
            "datasets": {},
            "samples": {},
            "projections": {},
            "updated_at": None,
        }
    )

    @classmethod
    def load(cls, path: Path) -> "Ledger":
        target = Path(path)
        if not target.is_file():
            return cls(path=target)
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise protocol.ProtocolError(f"cannot read T007 ledger {target}: {exc}") from exc
        if payload.get("kind") != "t007-ledger":
            raise protocol.ProtocolError(f"{target} is not a T007 ledger")
        if payload.get("scientific_version") != protocol.SCIENTIFIC_VERSION:
            raise protocol.ProtocolError("the ledger uses another scientific version")
        payload.setdefault("segments", {})
        payload.setdefault("datasets", {})
        payload.setdefault("samples", {})
        payload.setdefault("projections", {})
        return cls(path=target, data=payload)

    def save(self) -> None:
        if self.path is None:
            return
        self.data["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(f".{self.path.name}.tmp")
        temporary.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        temporary.replace(self.path)

    def charge(
        self,
        segment_id: str,
        *,
        seconds: float,
        kind: str,
        dataset: str,
        condition: Optional[str] = None,
        epoch: Optional[int] = None,
        detail: Optional[Mapping[str, Any]] = None,
    ) -> bool:
        """Charge one segment; return False when the same id was already billed."""
        protocol.validate_dataset(dataset)
        if float(seconds) < 0:
            raise protocol.ProtocolError("a ledger charge cannot be negative")
        segments = self.data["segments"]
        if segment_id in segments:
            return False
        segments[segment_id] = {
            "seconds": float(seconds),
            "kind": str(kind),
            "dataset": dataset,
            "condition": condition,
            "epoch": None if epoch is None else int(epoch),
            "detail": dict(detail or {}),
            "charged_at": time.time(),
        }
        bucket = self.data["datasets"].setdefault(
            dataset, {"used_seconds": 0.0, "segments": 0}
        )
        bucket["used_seconds"] = float(bucket["used_seconds"]) + float(seconds)
        bucket["segments"] = int(bucket["segments"]) + 1
        return True

    def used_seconds(self, dataset: Optional[str] = None) -> float:
        if dataset is None:
            return float(
                sum(float(bucket["used_seconds"]) for bucket in self.data["datasets"].values())
            )
        bucket = self.data["datasets"].get(dataset)
        return 0.0 if bucket is None else float(bucket["used_seconds"])

    def record_sample(self, sample: Mapping[str, Any]) -> None:
        self.data["samples"][str(sample["condition_slug"])] = dict(sample)

    def record_projection(self, dataset: str, projection: Mapping[str, Any]) -> None:
        self.data["projections"][dataset] = dict(projection)

    def segment_count(self) -> int:
        return len(self.data["segments"])


def _sample_for_condition(
    samples: Sequence[Mapping[str, Any]], method: str
) -> Optional[Mapping[str, Any]]:
    for sample in samples:
        if sample.get("condition", {}).get("method") == method:
            return sample
    return None


def expected_conditions(dataset: str) -> List[protocol.Condition]:
    return protocol.condition_matrix(dataset)


def assess_admission(
    *,
    dataset: str,
    samples: Sequence[Mapping[str, Any]],
    remaining_conditions: Sequence[protocol.Condition],
    ledger: Ledger,
    resource_gate: Mapping[str, Any],
    dataset_projections: Mapping[str, float],
    previous_evidence: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    """Return a machine-readable cost/resource decision for one granularity."""
    protocol.validate_dataset(dataset)
    problems: List[str] = []
    checks: Dict[str, Any] = {}
    self_sample = _sample_for_condition(samples, protocol.METHOD_SELF)
    graph_sample = _sample_for_condition(samples, protocol.METHOD_PUBLISHED)
    shuffled_sample = _sample_for_condition(samples, protocol.METHOD_SHUFFLED)
    if self_sample is None or graph_sample is None or shuffled_sample is None:
        problems.append(
            "the three protocol samples (self, published alpha=1, shuffled alpha=1 "
            "seed 0) are required before the cost gate"
        )
    sample_checks = {}
    for label, sample in (
        ("self", self_sample),
        ("published", graph_sample),
        ("shuffled", shuffled_sample),
    ):
        if sample is None:
            continue
        t10 = float(sample["T10"])
        projection = float(sample["projected_fit_seconds"])
        ok = bool(
            t10 <= protocol.COST_LIMITS["sample_seconds"]
            and projection <= protocol.COST_LIMITS["fit_seconds"]
        )
        sample_checks[label] = {
            "T10": t10,
            "steady_state_median_6_10": float(sample["steady_state_median_6_10"]),
            "projected_fit_seconds": projection,
            "sample_limit_seconds": int(protocol.COST_LIMITS["sample_seconds"]),
            "single_limit_seconds": int(protocol.COST_LIMITS["fit_seconds"]),
            "status": "pass" if ok else "fail",
        }
        if not ok:
            problems.append(f"{label} sample breaches the cost line")
    checks["samples"] = sample_checks
    if not all(entry["status"] == "pass" for entry in sample_checks.values()):
        problems.append("at least one protocol sample failed its cost line")

    if self_sample is not None:
        self_projection = float(self_sample["projected_fit_seconds"])
    else:
        self_projection = float(protocol.COST_LIMITS["fit_seconds"])
    if graph_sample is not None and shuffled_sample is not None:
        graph_projection = max(
            float(graph_sample["projected_fit_seconds"]),
            float(shuffled_sample["projected_fit_seconds"]),
        )
    else:
        graph_projection = float(protocol.COST_LIMITS["fit_seconds"])
    estimates: Dict[str, float] = {}
    over_limit: List[str] = []
    sampled_by_slug = {
        str(sample.get("condition_slug")): sample for sample in samples
    }
    for condition in remaining_conditions:
        sample = sampled_by_slug.get(condition.slug())
        if sample is not None:
            # The ten sampled epochs are already billed; only the remainder projects.
            estimate = max(
                0.0,
                float(sample["projected_fit_seconds"]) - float(sample["T10"]),
            )
        else:
            estimate = self_projection if condition.is_self else graph_projection
        estimates[condition.slug()] = estimate
        if estimate > protocol.COST_LIMITS["fit_seconds"]:
            over_limit.append(condition.slug())
    checks["single_trajectory"] = {
        "self_projection": self_projection,
        "graph_projection": graph_projection,
        "limit_seconds": int(protocol.COST_LIMITS["fit_seconds"]),
        "over_limit": over_limit,
        "status": "pass" if not over_limit else "fail",
    }
    if over_limit:
        problems.append(f"{len(over_limit)} conditions exceed the single-trajectory line")

    used = ledger.used_seconds(dataset)
    remaining_projection = float(sum(estimates.values()))
    reserved = remaining_projection * float(protocol.COST_LIMITS["reserve_factor"])
    group_total = used + reserved
    group_limit = float(protocol.COST_LIMITS["group_seconds"][dataset])
    checks["group_projection"] = {
        "used_seconds": used,
        "remaining_projection_seconds": remaining_projection,
        "reserve_factor": float(protocol.COST_LIMITS["reserve_factor"]),
        "reserved_seconds": reserved,
        "projected_total_seconds": group_total,
        "limit_seconds": group_limit,
        "status": "pass" if group_total <= group_limit else "fail",
    }
    if group_total > group_limit:
        problems.append(
            f"{dataset} projected {group_total:.0f}s exceeds its {group_limit:.0f}s cap"
        )

    others = {
        name: float(value)
        for name, value in dataset_projections.items()
        if name != dataset
    }
    cumulative = group_total + sum(others.values())
    cumulative_limit = float(protocol.COST_LIMITS["cumulative_seconds"])
    checks["cumulative_projection"] = {
        "dataset_total_seconds": group_total,
        "other_dataset_projections_seconds": others,
        "projected_total_seconds": cumulative,
        "limit_seconds": cumulative_limit,
        "status": "pass" if cumulative <= cumulative_limit else "fail",
    }
    if cumulative > cumulative_limit:
        problems.append(
            f"cumulative projection {cumulative:.0f}s exceeds the {cumulative_limit:.0f}s cap"
        )

    checks["resources"] = dict(resource_gate)
    if resource_gate.get("status") != "pass":
        problems.append("the preflight resource gate did not pass")

    order = list(protocol.DATASETS)
    index = order.index(dataset)
    previous = [] if index == 0 else [order[index - 1]]
    previous_checks = {}
    for name in previous:
        evidence = previous_evidence.get(name)
        status = None if evidence is None else evidence.get("status")
        previous_checks[name] = {
            "evidence_present": evidence is not None,
            "status": status,
        }
        if evidence is None or status != "pass":
            problems.append(
                f"{dataset} cannot start without a comparable pass for the previous "
                f"granularity {name}"
            )
    checks["previous_granularity"] = previous_checks

    decision = {
        "kind": "t007-cost-decision",
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "dataset": dataset,
        "checks": checks,
        "problems": problems,
        "admitted": not problems,
        "status": "pass" if not problems else "paused",
        "matrix_may_expand": not problems,
        "pause": None
        if not problems
        else {
            "reason": "cost_or_resource_gate",
            "dataset": dataset,
            "problems": list(problems),
            "retain_last_complete_epoch": True,
        },
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    decision["decision_id"] = protocol.content_sha256(decision)
    return decision
