"""阶段准入规则：控制 ``a`` -> ``b`` / ``next-tier`` -> ``report`` / ``stop`` 唯一转移。

规则对齐 D045 / ``P2-t008-evolvegcn-h-L6-H3-v1``：
1. 所有 ``a`` 阶段 6 项门控全部 PASS -> 允许执行同档独立 ``b`` 重复运行；
2. 仅 ``budget_tail_stability`` FAIL（其余 5 项 ``a`` 门全 PASS），且配置了下一更高轮次档位
   （如 ``500 -> 800 -> 1200``）且剩余累计预算足以覆盖下一档全矩阵外推 -> 允许向下一档续训；
3. ``a`` 阶段全部通过且全部 3 对 ``a/b`` 重复门（``<= 1e-6``）通过 -> 解锁 ``report``；
4. 其余情形一律停在当前阶段并保留已收集证据。
"""

from __future__ import annotations

import statistics
from typing import Any, Dict, Mapping, Optional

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


def transition_id(plan: Any, from_tier_id: str, to_tier_id: str) -> str:
    return f"stage-transition:{plan.sha256}:{from_tier_id}->{to_tier_id}"


def a_stage_gates(
    *,
    selection: Mapping[str, Any],
    a_runs: Mapping[int, Mapping[str, Any]],
    tier: Any,
) -> Dict[str, Any]:
    from . import diagnostics as ev_diag

    gates = {
        "frozen_evidence_identity": ev_diag.gate_evidence_identity(
            selection, a_runs, {}, tier=tier, roles=("a",)
        ),
        "complete_and_finite_trajectories": ev_diag.gate_completeness(
            a_runs, {}, tier=tier, roles=("a",)
        ),
        "definite_learning": ev_diag.gate_learning(a_runs),
        "beyond_zero_baseline": ev_diag.gate_beyond_zero(a_runs),
        "budget_tail_stability": ev_diag.gate_budget_tail(a_runs, tier=tier),
        "baseline_compatibility": ev_diag.gate_baseline_compatibility(a_runs),
    }
    statuses = [str(gate["status"]) for gate in gates.values()]
    if any(s == FAIL for s in statuses):
        overall = FAIL
    elif any(s == INCOMPLETE for s in statuses):
        overall = INCOMPLETE
    else:
        overall = PASS
    return {"status": overall, "gates": gates}


def _estimate_next_tier_matrix_seconds(
    a_runs: Mapping[int, Mapping[str, Any]],
    current_tier: Any,
    next_tier: Any,
) -> Optional[float]:
    epoch_means: list[float] = []
    for seed in protocol.SEEDS:
        ev = a_runs.get(seed)
        if ev is None:
            continue
        hist = ((ev.get("history") or {}).get("epochs")) or []
        steady = resources.steady_state_seconds(hist)
        if steady is None:
            secs = [float(rec["wall_seconds"]) for rec in hist if rec.get("wall_seconds") is not None]
            if secs:
                steady = float(statistics.median(secs))
        if steady is not None:
            epoch_means.append(float(steady))
    if not epoch_means:
        return None
    per_epoch = max(epoch_means)
    remaining_epochs = max(0, int(next_tier.epochs) - int(current_tier.epochs))
    # 下一档包含 3 个 a 续训（需补跑 remaining_epochs）和 3 个 b 全程训练（需跑 next_tier.epochs）
    a_extra = 3 * per_epoch * remaining_epochs * protocol.COST_RESERVE_FACTOR
    b_full = 3 * per_epoch * int(next_tier.epochs) * protocol.COST_RESERVE_FACTOR
    return float(a_extra + b_full)


def evaluate_next_stage(
    *,
    selection: Mapping[str, Any],
    a_runs: Mapping[int, Mapping[str, Any]],
    b_runs: Mapping[int, Mapping[str, Any]],
    resolved_plan: Any,
    tier: Any,
    remaining_budget_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    from . import diagnostics as ev_diag

    a_eval = a_stage_gates(selection=selection, a_runs=a_runs, tier=tier)
    gates = a_eval["gates"]
    next_tier = resolved_plan.next_tier(tier.id)

    b_identity = ev_diag.gate_evidence_identity(selection, a_runs, b_runs, tier=tier, roles=("b",))
    b_complete = ev_diag.gate_completeness(a_runs, b_runs, tier=tier, roles=("b",))
    repro = ev_diag.gate_reproducibility(a_runs, b_runs)

    # 判断是否仅 tail gate 失败
    non_tail_statuses = [gates[name]["status"] for name in A_STAGE_GATES if name != "budget_tail_stability"]
    tail_status = gates["budget_tail_stability"]["status"]

    if a_eval["status"] == INCOMPLETE:
        return {
            "action": "collect_a",
            "eligible": False,
            "reason": "a-stage trajectories or identities are incomplete",
            "next_tier": None,
            "report_unlocked": False,
        }

    if a_eval["status"] == PASS:
        if (
            b_identity["status"] == PASS
            and b_complete["status"] == PASS
            and repro["status"] == PASS
        ):
            return {
                "action": "report",
                "eligible": True,
                "reason": "all a-stage gates and a/b reproducibility gates passed",
                "next_tier": None,
                "report_unlocked": True,
            }
        if b_identity["status"] == FAIL or b_complete["status"] == FAIL or repro["status"] == FAIL:
            return {
                "action": "stop",
                "eligible": False,
                "reason": "b-stage identity, completeness or reproducibility gate failed",
                "next_tier": None,
                "report_unlocked": False,
            }
        return {
            "action": "run_b",
            "eligible": True,
            "reason": "all a-stage gates passed; independent same-tier b fits are authorized",
            "next_tier": None,
            "report_unlocked": False,
        }

    # a_eval == FAIL
    only_tail_failed = all(s == PASS for s in non_tail_statuses) and tail_status == FAIL
    if only_tail_failed and next_tier is not None:
        projected = _estimate_next_tier_matrix_seconds(a_runs, tier, next_tier)
        budget_ok = True
        if remaining_budget_seconds is not None and projected is not None:
            budget_ok = remaining_budget_seconds >= projected
        if budget_ok:
            return {
                "action": "next_tier",
                "eligible": True,
                "reason": (
                    f"only budget_tail_stability failed on tier {tier.id}; "
                    f"follow-up tier {next_tier.id} ({next_tier.epochs} epochs) is authorized"
                ),
                "next_tier": next_tier.to_payload(),
                "transition_id": transition_id(resolved_plan, tier.id, next_tier.id),
                "projected_next_tier_seconds": projected,
                "remaining_budget_seconds": remaining_budget_seconds,
                "report_unlocked": False,
            }
        return {
            "action": "stop",
            "eligible": False,
            "reason": (
                f"budget_tail_stability failed and remaining budget {remaining_budget_seconds}s "
                f"is below projected next tier {next_tier.id} cost {projected}s"
            ),
            "next_tier": next_tier.to_payload(),
            "projected_next_tier_seconds": projected,
            "remaining_budget_seconds": remaining_budget_seconds,
            "report_unlocked": False,
        }

    return {
        "action": "stop",
        "eligible": False,
        "reason": "a-stage failed non-tail gate(s) or no higher tier remains",
        "next_tier": None if next_tier is None else next_tier.to_payload(),
        "report_unlocked": False,
    }
