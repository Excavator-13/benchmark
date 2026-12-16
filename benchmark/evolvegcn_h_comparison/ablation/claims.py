"""T012 paired benefit rules and conclusion scoping (pure Python)."""

from __future__ import annotations

import math
import statistics
from typing import Any, Dict, List, Mapping, Optional, Sequence

from . import protocol as ab_protocol

GROUPS = (
    "inactive",
    "low",
    "medium",
    "high",
    "covered_nonself_neighbor",
    "uncovered_no_nonself_neighbor",
)


def _finite(value: Any) -> bool:
    return (
        value is not None
        and not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _benefit(reference: Any, candidate: Any) -> Optional[float]:
    if not (_finite(reference) and _finite(candidate)):
        return None
    reference = float(reference)
    if reference == 0.0:
        return None
    return (reference - float(candidate)) / reference


def _benefit_rule(values: Sequence[Optional[float]]) -> Dict[str, Any]:
    assessed = [v for v in values if v is not None]
    if len(values) != ab_protocol.REQUIRED_SEED_COUNT or len(assessed) != len(values):
        return {
            "assessable": False,
            "passed": False,
            "n": len(values),
            "assessed": len(assessed),
            "positive_seeds": None,
            "median_benefit": None,
            "required_positive": ab_protocol.MIN_PASSING_SEEDS,
            "min_median_benefit": ab_protocol.GAIN_MIN,
            "values": list(values),
        }
    positives = sum(1 for v in assessed if float(v) > 0.0)
    median = float(statistics.median(assessed))
    passed = positives >= ab_protocol.MIN_PASSING_SEEDS and median >= ab_protocol.GAIN_MIN
    return {
        "assessable": True,
        "passed": bool(passed),
        "n": len(values),
        "assessed": len(assessed),
        "positive_seeds": positives,
        "median_benefit": median,
        "required_positive": ab_protocol.MIN_PASSING_SEEDS,
        "min_median_benefit": ab_protocol.GAIN_MIN,
        "values": [float(v) for v in assessed],
    }


def _group_mae(section: Mapping[str, Any], name: str) -> Optional[float]:
    groups = section.get("groups") or {}
    row = groups.get(name)
    if not row:
        return None
    mae = row.get("MAE")
    return float(mae) if _finite(mae) else None


def evaluate_claims(
    claim_inputs: Mapping[str, Any],
    *,
    formal_conclusion_allowed: bool = True,
    environment_confounded: bool = False,
    gate_reasons: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Evaluate the frozen §6 paired rules on saved per-seed metrics."""
    per_seed = claim_inputs.get("per_seed") or {}
    seeds = [str(s) for s in ab_protocol.MODEL_SEEDS]
    rows: List[Dict[str, Any]] = []
    for seed in seeds:
        block = per_seed.get(seed)
        if not isinstance(block, Mapping):
            rows.append({"seed": int(seed), "present": False})
            continue
        b = block.get("B") or {}
        a = block.get("A") or {}
        c_list = list(block.get("C") or [])
        c_maes = [row.get("MAE") for row in c_list]
        c_ref = (
            float(sum(float(v) for v in c_maes) / len(c_maes))
            if c_maes and all(_finite(v) for v in c_maes)
            else None
        )
        c_rmse = (
            float(sum(float(row.get("RMSE")) for row in c_list) / len(c_list))
            if c_list and all(_finite(row.get("RMSE")) for row in c_list)
            else None
        )
        a_mae = a.get("MAE")
        b_mae = b.get("MAE")
        lv = block.get("LastValue") or {}
        lv_rmse = lv.get("RMSE")
        b_rmse = b.get("RMSE")
        degradation = (
            (float(b_rmse) - float(lv_rmse)) / float(lv_rmse)
            if _finite(b_rmse) and _finite(lv_rmse) and float(lv_rmse) != 0.0
            else None
        )
        rows.append(
            {
                "seed": int(seed),
                "present": True,
                "A_MAE": float(a_mae) if _finite(a_mae) else None,
                "B_MAE": float(b_mae) if _finite(b_mae) else None,
                "C_reference_MAE": c_ref,
                "C_MAEs": [float(v) if _finite(v) else None for v in c_maes],
                "A_benefit": _benefit(a_mae, b_mae),
                "C_benefit": _benefit(c_ref, b_mae),
                "B_RMSE": float(b_rmse) if _finite(b_rmse) else None,
                "LastValue_RMSE": float(lv_rmse) if _finite(lv_rmse) else None,
                "B_RMSE_degradation_vs_LastValue": degradation,
                "C_reference_RMSE": c_rmse,
            }
        )

    present = all(row.get("present") for row in rows)
    a_rule = _benefit_rule([row.get("A_benefit") for row in rows])
    c_rule = _benefit_rule([row.get("C_benefit") for row in rows])
    degradations = [row.get("B_RMSE_degradation_vs_LastValue") for row in rows]
    if present and all(_finite(v) for v in degradations):
        mean_degradation = float(sum(float(v) for v in degradations) / len(degradations))
        rmse_rule = {
            "assessable": True,
            "passed": bool(mean_degradation <= ab_protocol.RMSE_DEGRADATION_MAX),
            "mean_degradation": mean_degradation,
            "max_degradation": ab_protocol.RMSE_DEGRADATION_MAX,
        }
    else:
        rmse_rule = {"assessable": False, "passed": False, "mean_degradation": None}

    overall_gain = bool(
        present and a_rule["passed"] and c_rule["passed"] and rmse_rule["passed"]
    )
    comparisons = {"A_reference": a_rule, "C_reference": c_rule}

    group_results: Dict[str, Any] = {}
    passed_groups: List[str] = []
    for group in claim_inputs.get("group_names") or list(GROUPS):
        a_values: List[Optional[float]] = []
        c_values: List[Optional[float]] = []
        for seed in seeds:
            block = per_seed.get(seed) or {}
            a_mae = _group_mae(block.get("A") or {}, group)
            b_mae = _group_mae(block.get("B") or {}, group)
            c_maes = [_group_mae(row, group) for row in (block.get("C") or [])]
            c_ref = (
                float(sum(float(v) for v in c_maes) / len(c_maes))
                if c_maes and all(_finite(v) for v in c_maes)
                else None
            )
            a_values.append(_benefit(a_mae, b_mae))
            c_values.append(_benefit(c_ref, b_mae))
        a_group_rule = _benefit_rule(a_values)
        c_group_rule = _benefit_rule(c_values)
        group_pass = bool(a_group_rule["passed"] and c_group_rule["passed"])
        if group_pass:
            passed_groups.append(group)
        group_results[group] = {
            "A_reference": a_group_rule,
            "C_reference": c_group_rule,
            "passed": group_pass,
        }

    reasons: List[str] = list(gate_reasons or [])
    if not formal_conclusion_allowed:
        status = "invalid"
        formal_allowed = False
    elif overall_gain:
        status = "valid_gain"
        formal_allowed = True
    elif passed_groups:
        status = "valid_group_only"
        formal_allowed = True
    elif present and a_rule["assessable"] and c_rule["assessable"] and rmse_rule["assessable"]:
        status = "valid_no_gain"
        formal_allowed = True
    elif present and (not a_rule["assessable"] or not c_rule["assessable"]):
        status = "non_assessable"
        formal_allowed = True
        reasons.append("zero-denominator comparison is non-assessable; seeds were not dropped")
    else:
        status = "incomplete"
        formal_allowed = False
        reasons.append("missing paired seeds or required evidence")

    if overall_gain:
        scope = "overall"
    elif passed_groups:
        scope = "groups:" + ",".join(passed_groups)
    else:
        scope = "none"

    return {
        "status": status,
        "formal_conclusion_allowed": bool(formal_allowed and formal_conclusion_allowed),
        "overall_gain": overall_gain,
        "scope": scope,
        "group_claims": passed_groups,
        "group_results": group_results,
        "comparisons": comparisons,
        "rmse_constraint": rmse_rule,
        "per_seed": rows,
        "conditional_only": bool(environment_confounded),
        "attribution_allowed": bool(not environment_confounded),
        "reasons": reasons,
    }


def environment_confounding(devices_by_trajectory: Mapping[str, Any], branch_of: Mapping[str, str]) -> Dict[str, Any]:
    """Detect complete environment/branch confounding for the a-trajectory matrix."""
    sets: Dict[str, set] = {}
    for tid, device in devices_by_trajectory.items():
        branch = branch_of.get(tid)
        if branch is None:
            continue
        devices = [device] if isinstance(device, str) else device
        sets.setdefault(branch, set()).update(devices)
    branches = ["A", "B", "C"]
    disjoint = True
    for i, left in enumerate(branches):
        for right in branches[i + 1 :]:
            if sets.get(left, set()) & sets.get(right, set()):
                disjoint = False
    distinct_devices = set().union(*sets.values()) if sets else set()
    confounded = bool(
        disjoint and len(sets) == len(branches) and all(sets.get(b) for b in branches) and len(distinct_devices) >= 2
    )
    return {
        "confounded": confounded,
        "device_sets_by_branch": {key: sorted(value) for key, value in sets.items()},
        "interpretation": (
            "environment is completely confounded with graph branch; results are conditional only "
            "and cannot attribute the difference to graph edges alone"
            if confounded
            else "no complete environment/branch confounding detected"
        ),
    }
