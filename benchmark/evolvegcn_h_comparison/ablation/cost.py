"""T012 cost-sampling projection and cumulative admission checks."""

from __future__ import annotations

import math
import statistics
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from . import evidence as ab_evidence
from . import protocol as ab_protocol


def _finite(value: Any) -> bool:
    return (
        value is not None
        and not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def sample_projection(
    history: Sequence[Mapping[str, Any]],
    *,
    epochs: int,
    sample_epochs: int,
    steady_epochs: Sequence[int],
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """``T10 + 2*(epochs-10)*median(t6..t10)`` from recorded epoch timings."""
    records = [
        r
        for r in history
        if int(r.get("epoch", 0)) <= int(sample_epochs)
        and (device is None or str(r.get("device", device)) == str(device))
    ]
    t_sample = float(sum(float(r.get("wall_seconds", 0.0)) for r in records))
    by_epoch = {int(r.get("epoch", 0)): r for r in records}
    steady_values: List[float] = []
    for epoch in steady_epochs:
        record = by_epoch.get(int(epoch))
        if record is None or not _finite(record.get("wall_seconds")):
            return {
                "complete": False,
                "reason": f"missing wall_seconds for steady epoch {epoch}",
                "T10_seconds": t_sample if len(records) >= sample_epochs else None,
                "steady_median_seconds": None,
                "projection_seconds": None,
            }
        steady_values.append(float(record["wall_seconds"]))
    median = float(statistics.median(steady_values))
    projection = t_sample + ab_protocol.COST_FACTOR * (
        int(epochs) - int(sample_epochs)
    ) * median
    return {
        "complete": True,
        "T10_seconds": t_sample,
        "steady_epochs": [int(v) for v in steady_epochs],
        "steady_median_seconds": median,
        "epochs": int(epochs),
        "sample_epochs": int(sample_epochs),
        "projection_seconds": float(projection),
        "formula": "T10 + 2*(epochs-sample_epochs)*median(epoch_seconds[6..10])",
        "device": device,
    }


def timing_device(config: ab_protocol.AblationConfig) -> str:
    if config.device == "cuda":
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
            return f"cuda:{props.name}:{props.major}.{props.minor}"
    return config.device


def measurement_delivery(config: ab_protocol.AblationConfig) -> Path:
    device_key = ab_protocol.content_sha256(timing_device(config))
    return config.output_dir / "cost-measurements" / device_key


def _device_rounds(data: Mapping[str, Any], config: ab_protocol.AblationConfig) -> Dict[int, float]:
    completed = int(data["status"].get("completed_epoch", 0))
    device = timing_device(config)
    return {
        int(epoch): float(row["seconds"])
        for epoch, row in data["timing"].get("full_rounds", {}).items()
        if int(epoch) <= completed and row.get("device") == device
        and _finite(row.get("seconds")) and row["seconds"] >= 0
    }


def sample_rounds_needed(data: Mapping[str, Any], config: ab_protocol.AblationConfig) -> int:
    rounds = _device_rounds(data, config)
    end = int(data["status"].get("completed_epoch", 0))
    count = 0
    while end - count in rounds and count < config.sample_epochs:
        count += 1
    return config.sample_epochs - count


def measured_projection(data: Mapping[str, Any], config: ab_protocol.AblationConfig) -> Dict[str, Any]:
    rounds = _device_rounds(data, config)
    count = config.sample_epochs
    device = timing_device(config)
    for end in sorted(rounds):
        epochs = list(range(end - count + 1, end + 1))
        if all(epoch in rounds for epoch in epochs):
            history = [
                {"epoch": index, "wall_seconds": rounds[epoch], "device": device}
                for index, epoch in enumerate(epochs, 1)
            ]
            return {
                **sample_projection(history, epochs=config.epochs, sample_epochs=count,
                                    steady_epochs=config.steady_epochs, device=device),
                "measured_epochs": epochs,
            }
    return {"complete": False, "reason": f"missing {device} complete-round sample"}


def find_sample_projection(
    delivery: Path, spec: ab_protocol.TrajectorySpec, config: ab_protocol.AblationConfig,
) -> Optional[Dict[str, Any]]:
    for root in (delivery, measurement_delivery(config)):
        for attempt in ab_evidence.list_attempts(root, spec.trajectory_id):
            data = ab_evidence.load_attempt(root, spec.trajectory_id, attempt)
            if data["status"].get("state") not in {"sampled", "paused", "completed"}:
                continue
            projection = measured_projection(data, config)
            if projection["complete"]:
                return {
                    **projection,
                    "attempt": attempt,
                    "timing_path": (data["root"] / ab_protocol.RUN_FILES["timing"]).relative_to(delivery).as_posix(),
                    "measurement_only": root != delivery,
                }
    return None


def build_cost_sample(
    delivery: Any, config: ab_protocol.AblationConfig, specs: Sequence[ab_protocol.TrajectorySpec]
) -> Dict[str, Any]:
    delivery = Path(delivery)
    previous = ab_evidence.read_json(delivery / ab_protocol.DELIVERY_FILES["cost_sample"], default={})
    previous_rows = {row["trajectory_id"]: row for row in previous.get("entries", [])}
    entries: List[Dict[str, Any]] = []
    device = timing_device(config)
    for spec in specs:
        if not spec.is_sampled:
            continue
        previous_row = previous_rows.get(spec.trajectory_id, {})
        by_device = dict(previous_row.get("by_device", {}))
        measured = find_sample_projection(delivery, spec, config)
        if measured is not None:
            by_device[device] = measured
        elif by_device.get(device, {}).get("measurement_only"):
            by_device.pop(device)
        projection = by_device.get(device, {})
        entries.append(
            {
                "trajectory_id": spec.trajectory_id,
                "branch_label": spec.branch_label,
                "attempt": projection.get("attempt", previous_row.get("attempt")),
                "device": device,
                "by_device": by_device,
                "projection_seconds": projection.get("projection_seconds"),
                "T10_seconds": projection.get("T10_seconds"),
                "steady_median_seconds": projection.get("steady_median_seconds"),
                "complete": bool(projection.get("complete")),
            }
        )
    complete = bool(entries) and all(bool(e.get("complete")) for e in entries)
    return {
        "scientific_version": ab_protocol.SCIENTIFIC_VERSION,
        "grain": config.grain,
        "epochs": int(config.epochs),
        "sample_epochs": int(config.sample_epochs),
        "steady_epochs": [int(v) for v in config.steady_epochs],
        "entries": entries,
        "complete": complete,
        "recorded": ab_protocol.utc_now(),
    }


def _projection_for_branch(
    cost_doc: Mapping[str, Any], branch_label: str, device: str
) -> Optional[Mapping[str, Any]]:
    for row in cost_doc.get("entries", []):
        if row.get("branch_label") != branch_label:
            continue
        by_device = row.get("by_device") or {}
        record = by_device.get(device)
        if (record and record.get("complete")
                and _finite(record.get("projection_seconds")) and record["projection_seconds"] >= 0
                and _finite(record.get("steady_median_seconds")) and record["steady_median_seconds"] >= 0):
            return record
    return None


def evaluate_admission(
    delivery: Any,
    config: ab_protocol.AblationConfig,
    specs: Sequence[ab_protocol.TrajectorySpec],
    ledger: Any,
    *,
    attempts: Optional[Mapping[str, int]] = None,
) -> Dict[str, Any]:
    """Spent cost + remaining-fitting projection + 30% reporting reserve."""
    from pathlib import Path

    delivery = Path(delivery)
    cost_doc = ab_evidence.read_json(delivery / ab_protocol.DELIVERY_FILES["cost_sample"], default=None)
    if not cost_doc:
        return {
            "status": "incomplete",
            "reasons": ["cost-sample.json is missing"],
            "spent_seconds": ledger.total_charged_seconds(),
        }
    device = timing_device(config)
    branch_labels = ("A", "B", "C0")
    records_by_branch = {
        label: _projection_for_branch(cost_doc, label, device) for label in branch_labels
    }
    projection_by_branch = {
        label: record["projection_seconds"] if record is not None else None
        for label, record in records_by_branch.items()
    }
    missing_branches = [label for label, record in records_by_branch.items() if record is None]
    if missing_branches:
        return {
            "status": "incomplete",
            "reasons": [
                f"no {device} cost projection for branch(es) {missing_branches}; "
                "device change needs restricted re-measurement"
            ],
            "spent_seconds": ledger.total_charged_seconds(),
            "projection_by_branch": projection_by_branch,
        }

    per_trajectory: List[Dict[str, Any]] = []
    remaining_total = 0.0
    for spec in specs:
        completed = ab_evidence.find_completed_attempt(
            delivery, spec.trajectory_id, epochs=config.epochs
        )
        if completed is not None:
            per_trajectory.append(
                {"trajectory_id": spec.trajectory_id, "state": "completed", "remaining_seconds": 0.0}
            )
            continue
        # seeds 1/2 and C1/C2 reuse the sampled branch estimate; C uses C0 when only C0 exists.
        lookup = spec.branch_label
        if lookup not in projection_by_branch:
            lookup = "C0" if spec.branch == "C" else spec.branch
        projection = records_by_branch[lookup]
        candidates = ab_evidence.list_attempts(delivery, spec.trajectory_id)
        if attempts and spec.trajectory_id in attempts:
            attempt = attempts[spec.trajectory_id]
        else:
            attempt = next((candidate for candidate in candidates
                            if ab_evidence.attempt_status(delivery, spec.trajectory_id, candidate).get("state")
                            in {"running", "sampled", "paused"}), None)
        remaining = float(projection["projection_seconds"])
        if attempt in candidates:
            data = ab_evidence.load_attempt(delivery, spec.trajectory_id, attempt)
            recovery = data["root"] / ab_protocol.RUN_FILES["last_recovery"]
            completed = int(data["status"].get("completed_epoch", 0))
            if recovery.is_file() and 0 < completed <= config.epochs:
                remaining = ab_protocol.COST_FACTOR * (config.epochs - completed) * float(
                    projection["steady_median_seconds"]
                )
        if remaining > float(config.limits.time_seconds or float("inf")):
            return {
                "status": "fail",
                "reasons": [
                    f"{spec.trajectory_id}: estimated {remaining:.3f}s exceeds time_seconds limit "
                    f"{config.limits.time_seconds}"
                ],
                "spent_seconds": ledger.total_charged_seconds(),
            }
        remaining_total += float(remaining)
        per_trajectory.append(
            {
                "trajectory_id": spec.trajectory_id,
                "state": "remaining",
                "remaining_seconds": float(remaining),
                "attempt_seen": attempt,
            }
        )
    spent = float(ledger.total_charged_seconds())
    reserve = ab_protocol.REPORT_RESERVE_FACTOR - 1.0
    report_reserve = reserve * remaining_total
    total_required = spent + remaining_total + report_reserve
    spend_limit = config.limits.spend_seconds
    checks = {
        "spent_seconds": spent,
        "remaining_fitting_projection_seconds": remaining_total,
        "report_reserve_fraction": reserve,
        "report_reserve_seconds": report_reserve,
        "total_required_seconds": total_required,
        "spend_limit_seconds": spend_limit,
        "spend_limit_ok": spend_limit is not None and total_required <= float(spend_limit),
        "time_limit_ok": config.limits.time_seconds is not None
        and max((p["remaining_seconds"] for p in per_trajectory), default=0.0)
        <= float(config.limits.time_seconds),
    }
    reasons: List[str] = []
    if not checks["spend_limit_ok"]:
        reasons.append(
            f"spent+remaining+30% reserve {total_required:.3f}s exceeds spend limit {spend_limit}"
        )
    if not checks["time_limit_ok"]:
        reasons.append("a remaining fit projection exceeds the time limit")
    status = "pass" if not reasons else "fail"
    return {
        "status": status,
        "checks": checks,
        "per_trajectory": per_trajectory,
        "projection_by_branch": projection_by_branch,
        "reasons": reasons,
        "evaluated": ab_protocol.utc_now(),
    }


def update_device_projection(
    delivery: Any,
    config: ab_protocol.AblationConfig,
    specs: Sequence[ab_protocol.TrajectorySpec],
) -> Dict[str, Any]:
    """Refresh projections from the current device's complete-round timings."""
    delivery = Path(delivery)
    cost_doc = ab_evidence.read_json(delivery / ab_protocol.DELIVERY_FILES["cost_sample"], default=None)
    if not cost_doc:
        raise ab_protocol.T012Error("cost-sample.json is required before a device projection update")
    updated = build_cost_sample(delivery, config, specs)
    from .. import artifacts as t008_artifacts

    t008_artifacts.write_json_atomic(delivery / ab_protocol.DELIVERY_FILES["cost_sample"], updated)
    return updated
