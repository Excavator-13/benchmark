"""Shared stage admission rules for configured staged experiments.

The same evaluator decides what may happen next for ``diagnose``, ``fit`` and the
explicit ``stage`` command.  It consumes only saved evidence: the frozen
same-tier selection, the verified a-stage runs, the resolved configuration tier
and the continuing batch ledger.  Test labels are never read here.

Rules (D045 region and any other configured plan):

* every a-stage gate passes  -> independent same-tier b fits are eligible;
* only the tail gate fails, a next tier is configured and the remaining balance
  covers that tier's complete matrix -> one explicitly requested follow-up tier;
* every required a/b pair passes -> the explicit four-window report is eligible;
* anything else -> stop and retain the evidence.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from . import protocol, resources

PASS = "pass"
FAIL = "fail"
INCOMPLETE = "incomplete"

A_STAGE_GATES = (
    "frozen_evidence_identity",
    "complete_and_finite_trajectories",
    "definite_learning",
    "beyond_zero_baseline",
    "budget_tail_stability",
    "baseline_compatibility",
)


def transition_id(
    plan: Any, from_tier_id: str, to_tier_id: str
) -> str:
    return f"stage-transition:{plan.sha256}:{from_tier_id}->{to_tier_id}"


def _tier_view(payload: Mapping[str, Any]) -> Any:
    from .diagnostics import _TierPayload

    return _TierPayload(payload)


def _gate_status(gate: Mapping[str, Any]) -> str:
    return str(gate.get("status", INCOMPLETE))


def a_stage_gates(
    *,
    selection: Mapping[str, Any],
    a_runs: Mapping[int, Mapping[str, Any]],
    ridge: Optional[Mapping[str, Any]],
    tier: Any,
) -> Dict[str, Any]:
    """Evaluate every a-stage gate from saved evidence only."""
    from . import diagnostics as temporal_diagnostics

    gates = {
        "frozen_evidence_identity": temporal_diagnostics.gate_evidence_identity(
            selection, a_runs, {}, tier=tier
        ),
        "complete_and_finite_trajectories": temporal_diagnostics.gate_a_completeness(
            a_runs, tier=tier
        ),
        "definite_learning": temporal_diagnostics.gate_learning(a_runs),
        "beyond_zero_baseline": temporal_diagnostics.gate_beyond_zero(a_runs),
        "budget_tail_stability": temporal_diagnostics.gate_budget_tail(
            a_runs, tier=tier
        ),
    }
    baselines = temporal_diagnostics._baseline_compatibility(a_runs, ridge)
    mismatch = list(((baselines.get("ridge") or {}).get("mismatches")) or ())
    baseline_status = baselines.get("status", INCOMPLETE)
    if baseline_status != PASS and mismatch:
        baseline_status = FAIL
    gates["baseline_compatibility"] = {
        "name": "baseline_compatibility",
        "status": baseline_status,
        "reasons": list(baselines.get("reasons") or ()),
        "evidence": baselines,
    }
    statuses = [_gate_status(gate) for gate in gates.values()]
    if any(value == FAIL for value in statuses):
        status = FAIL
    elif any(value == INCOMPLETE for value in statuses):
        status = INCOMPLETE
    else:
        status = PASS
    return {"status": status, "gates": gates}


def count_completed_tier_fits(
    selection: Optional[Mapping[str, Any]],
    a_runs: Mapping[int, Mapping[str, Any]],
    b_runs: Mapping[int, Mapping[str, Any]],
) -> Dict[str, Any]:
    """Count distinct completed fits of the current tier from saved evidence."""
    seen: Dict[str, Dict[str, Any]] = {}
    for candidate in (selection or {}).get("candidates") or ():
        resources.check_stage_budget()
        if candidate.get("status") != "complete":
            continue
        directory = str(Path(candidate["run_dir"]).resolve())
        seen[directory] = {
            "run_id": candidate.get("run_id"),
            "role": "screening",
            "seed": candidate.get("seed"),
        }
    for label, runs in (("a", a_runs), ("b", b_runs)):
        for seed, run in runs.items():
            resources.check_stage_budget()
            if run.get("state") != "completed":
                continue
            directory = str(Path(run["run_dir"]).resolve())
            seen[directory] = {
                "run_id": run.get("run_id"),
                "role": label,
                "seed": int(seed),
            }
    return {"count": len(seen), "fits": sorted(
        ({"run_dir": directory, **info} for directory, info in seen.items()),
        key=lambda item: item["run_dir"],
    )}


def _next_tier_cost(
    *,
    plan: Any,
    tier: Any,
    next_tier: Any,
    a_runs: Mapping[int, Mapping[str, Any]],
    ledger_path: Optional[Path],
    batch_id: str,
    completed_fits: int,
) -> Dict[str, Any]:
    import json

    from . import plan as temporal_plan

    reference = a_runs.get(0) or next(iter(a_runs.values()), None)
    if reference is None:
        return {
            "status": INCOMPLETE,
            "reason": "no completed predecessor trajectory anchors the projection",
        }
    history = (reference.get("history") or {}).get("epochs") or []
    cost_path = Path(reference["run_dir"]) / protocol.RUN_DIRECTORY_FILES["cost"]
    setup_seconds = 0.0
    if cost_path.is_file():
        payload = json.loads(cost_path.read_text(encoding="utf-8"))
        setup_seconds = float(payload.get("setup_seconds") or 0.0)
    if ledger_path is None or not Path(ledger_path).is_file():
        return {
            "status": INCOMPLETE,
            "reason": (
                "the original batch ledger is unavailable; the follow-up matrix "
                "cannot be priced"
            ),
            "measurements": {"history_epochs": len(history)},
        }
    ledger = resources.Ledger(Path(ledger_path), batch_id=batch_id, require_existing=True)
    remaining = ledger.remaining_seconds()
    projection = resources.next_tier_projection(
        history,
        predecessor_epochs=int(tier.epochs),
        successor_epochs=int(next_tier.epochs),
        setup_seconds=setup_seconds,
        remaining_seconds=remaining,
        outstanding_fits=int(temporal_plan.MAX_TIER_FITS),
        tier_fit_limit=int(temporal_plan.MAX_TIER_FITS),
    )
    projection.update(
        {
            "completed_tier_fits": int(completed_fits),
            "ledger_path": str(Path(ledger_path).resolve()),
            "ledger_id": ledger.payload.get("ledger_id"),
            "batch_id": batch_id,
            "remaining_balance_seconds": remaining,
        }
    )
    return projection


def evaluate_stage(
    *,
    plan: Any,
    tier: Any,
    selection: Optional[Mapping[str, Any]] = None,
    a_runs: Optional[Mapping[int, Mapping[str, Any]]] = None,
    b_runs: Optional[Mapping[int, Mapping[str, Any]]] = None,
    ridge: Optional[Mapping[str, Any]] = None,
    diagnostics: Optional[Mapping[str, Any]] = None,
    ledger_path: Optional[Path] = None,
    batch_id: str = "p02-t006",
) -> Dict[str, Any]:
    """Return the admissible next operation for one resolved tier."""
    from . import plan as temporal_plan

    a_runs = dict(a_runs or {})
    b_runs = dict(b_runs or {})
    selection = selection or {}
    stage = a_stage_gates(selection=selection, a_runs=a_runs, ridge=ridge, tier=tier)
    counts = count_completed_tier_fits(selection, a_runs, b_runs)
    next_tier = plan.next_tier(tier.id)
    gate_statuses = {
        name: _gate_status(gate) for name, gate in stage["gates"].items()
    }
    tail_status = gate_statuses.get("budget_tail_stability")
    others = {
        name: status
        for name, status in gate_statuses.items()
        if name != "budget_tail_stability"
    }
    tail_only_failure = (
        tail_status == FAIL
        and all(status == PASS for status in others.values())
        and bool(others)
    )
    readiness = None
    learning_ready = False
    if diagnostics is not None:
        readiness = str(diagnostics.get("status"))
        learning_ready = bool(diagnostics.get("learning_ready"))
    reasons: list = []
    cost_record: Optional[Dict[str, Any]] = None
    transition: Optional[Dict[str, Any]] = None
    next_step = "stop"
    from . import diagnostics as temporal_diagnostics

    repetition = temporal_diagnostics.gate_repetition(a_runs, b_runs)
    if repetition["status"] == FAIL:
        reasons.extend(repetition["reasons"])
    elif learning_ready:
        next_step = "report"
    elif stage["status"] == PASS:
        next_step = "b"
    elif tail_only_failure and next_tier is not None:
        cost_record = _next_tier_cost(
            plan=plan,
            tier=tier,
            next_tier=next_tier,
            a_runs=a_runs,
            ledger_path=ledger_path,
            batch_id=batch_id,
            completed_fits=counts["count"],
        )
        if cost_record.get("status") == "ok":
            next_step = "next-tier"
            predecessor = a_runs[0]
            transition = {
                "transition_id": transition_id(plan, tier.id, next_tier.id),
                "plan_sha256": plan.sha256,
                "from_tier_id": tier.id,
                "to_tier_id": next_tier.id,
                "to_epochs": int(next_tier.epochs),
                "cost": cost_record,
                "predecessor_data": {
                    "dataset": predecessor["dataset"],
                    "mode": predecessor["mode"],
                    "source_sha256": predecessor["data_sha256"],
                    "node_keys_sha256": predecessor["keys_sha256"],
                    "split": predecessor["split"],
                },
            }
        else:
            next_step = "stop"
            reasons.extend(
                str(item)
                for item in (
                    cost_record.get("reasons")
                    or [cost_record.get("reason")]
                )
                if item
            )
    else:
        if tail_only_failure and next_tier is None:
            reasons.append(
                f"tier {tier.id!r} is the final configured tier; a tail failure stops"
            )
        if not tail_only_failure and stage["status"] != PASS:
            failing = [
                name for name, status in gate_statuses.items() if status == FAIL
            ]
            incomplete = [
                name for name, status in gate_statuses.items() if status == INCOMPLETE
            ]
            if failing:
                reasons.append(f"failing a-stage gate(s): {failing}")
            if incomplete:
                reasons.append(f"incomplete a-stage gate(s): {incomplete}")
    if next_step == "b":
        missing_b = [seed for seed in protocol.SEEDS if seed not in b_runs]
        if not missing_b:
            # Every required pair exists: let the full readiness result speak.
            next_step = "report" if learning_ready else "stop"
            reasons.append(
                "all required a/b pairs are present but full readiness is not "
                "satisfied; the tier stops"
            )
    return {
        "plan_sha256": plan.sha256,
        "tier_id": tier.id,
        "tier": tier.to_payload(),
        "a_stage": stage,
        "a_stage_status": stage["status"],
        "tail_only_failure": tail_only_failure,
        "next_tier": (
            {"tier_id": next_tier.id, "epochs": int(next_tier.epochs)}
            if next_tier is not None
            else None
        ),
        "completed_tier_fits": counts,
        "readiness": readiness,
        "learning_ready": learning_ready,
        "next": next_step,
        "cost": cost_record,
        "transition": transition,
        "reasons": reasons,
        "gates": gate_statuses,
        "test_scores_used": False,
    }


def decision_sha256(admission: Mapping[str, Any]) -> str:
    return protocol.content_sha256(
        {key: value for key, value in admission.items() if key != "decision_sha256"}
    )


def verify_admission(
    admission: Mapping[str, Any],
    *,
    plan: Any,
    tier: Any,
    expected_next: str,
) -> Dict[str, Any]:
    """Validate one explicit stage decision before a fit may act on it."""
    if not isinstance(admission, Mapping):
        raise protocol.ProtocolError("a stage admission must be a JSON object")
    recorded = admission.get("decision_sha256")
    digest = decision_sha256(admission)
    if recorded != digest:
        raise protocol.ProtocolError("the stage admission content identity is invalid")
    if admission.get("plan_sha256") != plan.sha256:
        raise protocol.ProtocolError(
            "the stage admission was decided under a different configuration"
        )
    stage = admission.get("decision") or {}
    decision_tier = str(stage.get("tier_id"))
    if expected_next == "next-tier":
        previous = plan.previous_tier(tier.id)
        transition = admission.get("transition") or {}
        if (previous is None or decision_tier != previous.id
                or transition.get("transition_id") != transition_id(plan, previous.id, tier.id)):
            raise protocol.ProtocolError(
                f"the stage admission describes tier {decision_tier!r}; the "
                f"requested follow-up is tier {tier.id!r}"
            )
    elif decision_tier != tier.id:
        raise protocol.ProtocolError(
            f"the stage admission describes tier {decision_tier!r}; the "
            f"requested tier is {tier.id!r}"
        )
    if stage.get("next") != expected_next:
        raise protocol.ProtocolError(
            f"the stage admission permits {stage.get('next')!r}; this request needs "
            f"{expected_next!r}"
        )
    return admission


def load_linked_runs(inputs, *, plan, tier):
    from . import diagnostics

    groups = {}
    for group in ("a_runs", "b_runs"):
        runs = groups[group] = {}
        for seed, link in (inputs.get(group) or {}).items():
            run = diagnostics.load_run_evidence(
                Path(link["run_dir"]), resolved_plan=plan, tier_id=tier.id
            )
            if any(run[field] != link.get(field) for field in (
                "run_id", "state", "condition_id", "evidence_sha256"
            )):
                raise protocol.ProtocolError(f"stale saved evidence for {group} seed {seed}")
            runs[int(seed)] = run
    return groups["a_runs"], groups["b_runs"]


def verify_b_admission(admission, *, plan, tier, config, purpose, completed_b=None):
    from . import checks, diagnostics, selection

    verify_admission(admission, plan=plan, tier=tier, expected_next="b")
    if admission.get("purpose") != purpose:
        raise protocol.ProtocolError("the b admission belongs to a different execution purpose")
    frozen = selection.load_selection(
        Path(admission["block_dir"]), resolved_plan=plan, tier_id=tier.id
    )
    if frozen.get("selection_sha256") != admission.get("selection_sha256"):
        raise protocol.ProtocolError("the b admission refers to a different frozen selection")
    a_runs, b_runs = load_linked_runs(admission["inputs"], plan=plan, tier=tier)
    ridge_link = admission.get("ridge") or {}
    ridge = checks.read_json(Path(ridge_link["path"])) if ridge_link else None
    if protocol.content_sha256(ridge) != ridge_link.get("sha256"):
        raise protocol.ProtocolError("the b admission's Ridge evidence is missing or stale")
    if a_stage_gates(selection=frozen, a_runs=a_runs, ridge=ridge, tier=tier)["status"] != PASS:
        raise protocol.ProtocolError("a b fit requires a passing a-stage in its own tier")
    b_runs.update(completed_b or {})
    if diagnostics.gate_repetition(a_runs, b_runs)["status"] == FAIL:
        raise protocol.ProtocolError("a failed a/b pair stops further b fits in this tier")
    reference = a_runs.get(config.seed)
    if reference is None or reference["config_payload"] != config.to_payload():
        raise protocol.ProtocolError("the b fit differs from the frozen same-seed a configuration")
    return reference


def record_transition(
    *,
    ledger_path: Path,
    batch_id: str,
    plan: Any,
    from_tier: Any,
    to_tier: Any,
    decision: Mapping[str, Any],
    cost: Mapping[str, Any],
    destination: Optional[Path] = None,
) -> Dict[str, Any]:
    """Persist the one-shot tier transition under the ledger's own lock."""
    ledger = resources.Ledger(Path(ledger_path), batch_id=batch_id, require_existing=True)
    identity = transition_id(plan, from_tier.id, to_tier.id)
    entry = ledger.record_transition(
        execution_id=identity,
        note=(
            f"{plan.sha256}:{from_tier.id}->{to_tier.id}"
        ),
        payload={
            "plan_sha256": plan.sha256,
            "from_tier_id": from_tier.id,
            "to_tier_id": to_tier.id,
            "from_epochs": int(from_tier.epochs),
            "to_epochs": int(to_tier.epochs),
            "decision_sha256": decision.get("decision_sha256"),
            "decision": dict(decision),
            "destination": str(destination.resolve()) if destination is not None else None,
            "projected_seconds": cost.get("projected_seconds"),
            "remaining_seconds": cost.get("remaining_seconds"),
            "ledger_id": ledger.payload.get("ledger_id"),
        },
    )
    return entry


def find_transition(
    *,
    ledger_path: Path,
    batch_id: str,
    plan: Any,
    from_tier_id: str,
    to_tier_id: str,
) -> Optional[Dict[str, Any]]:
    path = Path(ledger_path)
    if not path.is_file():
        return None
    ledger = resources.Ledger(path, batch_id=batch_id, require_existing=True)
    identity = transition_id(plan, from_tier_id, to_tier_id)
    for entry in ledger.payload["entries"]:
        if entry.get("execution_id") == identity:
            return entry
    return None


def require_recorded_transition(ledger, plan, tier, admission):
    verify_admission(admission, plan=plan, tier=tier, expected_next="next-tier")
    previous = plan.previous_tier(tier.id)
    identity = transition_id(plan, previous.id, tier.id)
    for entry in ledger.payload["entries"]:
        if entry.get("execution_id") != identity:
            continue
        transition = entry.get("transition") or {}
        cost = admission["decision"].get("cost") or {}
        if (transition.get("decision_sha256") == admission["decision_sha256"]
                and transition.get("ledger_id") == cost.get("ledger_id") == ledger.payload["ledger_id"]
                and cost.get("batch_id") == ledger.batch_id
                and cost.get("ledger_path") == str(ledger.path)
                and transition.get("projected_seconds") == cost.get("projected_seconds")):
            return transition
    raise protocol.ProtocolError("the supplied decision is not the transition recorded on this ledger")


def verify_transition_data(admission: Mapping[str, Any], identity: Mapping[str, Any]) -> None:
    """Require the same demand, canonical keys and split in the new tier."""
    transition = admission["decision"].get("transition") or {}
    predecessor = transition.get("predecessor_data")
    if not isinstance(predecessor, Mapping):
        raise protocol.ProtocolError("the recorded follow-up is missing its predecessor data identity")
    expected = {
        field: identity.get(field)
        for field in ("dataset", "mode", "source_sha256", "node_keys_sha256")
    }
    expected["split"] = protocol.split_payload()
    if any(not value for value in expected.values()):
        raise protocol.ProtocolError("the follow-up fit is missing its data identity")
    mismatched = [field for field, value in expected.items() if predecessor.get(field) != value]
    if mismatched:
        raise protocol.ProtocolError(
            "the follow-up fit differs from its predecessor data identity: " + ", ".join(mismatched)
        )
