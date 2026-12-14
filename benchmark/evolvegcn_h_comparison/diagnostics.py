"""阶段诊断门控、``a/b`` 可复现性检验与验证集按需对照触发判断模块。

核心职责：
1. 实施第 5 节前瞻性 readiness 门：
   - ``frozen_evidence_identity``（含 ``graph_mode`` / ``shuffle_seed`` / 图与覆盖哈希 / 协议 / 计划一致）
   - ``complete_and_finite_trajectories``（全轮数完整轨迹、无 NaN、含固定权重重评得分与梯度裁剪）
   - ``definite_learning``（至少 ``2/3`` ``a`` 种子训练集相对 init MSE ``-10%`` 且验证集 ``-5%``）
   - ``beyond_zero_baseline``（至少 ``2/3`` ``a`` 种子验证 MAE 比 Zero 低 ``>= 5%``）
   - ``budget_tail_stability``（至少 ``2/3`` ``a`` 种子末段相对验证降幅 ``<= 1%``）
   - ``baseline_compatibility``（同源基准兼容）
   - ``a_vs_b_reproducibility``（全部 3 组 ``a/b`` 均达标且验证集规范化 MAE 差异 ``<= 1e-6``）
2. 实施 ``control_trigger``：
   仅读取 3 个 ``a`` 种子的验证原始单位 MSE（均值与中位数），与同粒度 ``LastValue``（及可选
   ``--gru-reference``）最优参考值对比；若相对差距 ``<= 5%``，判定触发 ``no_edge`` 与
   ``shuffled`` 对照；全程绝不读取或暴露任何测试窗指标。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import artifacts, checks, protocol, resources

PASS = "pass"
FAIL = "fail"
INCOMPLETE = "incomplete"


class _TierPayload:
    def __init__(self, payload: Mapping[str, Any]):
        self.id = str(payload["id"])
        self.epochs = int(payload["epochs"])
        self.diagnostic_epochs = tuple(int(v) for v in payload["diagnostic_epochs"])
        self.tail_start_epoch = int(payload["tail_start_epoch"])
        self.tail_end_epoch = int(payload["tail_end_epoch"])


def _finite(value: Any) -> bool:
    if value is None or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _gate_result(
    name: str,
    *,
    status: str,
    threshold: Any,
    per_seed: Sequence[Mapping[str, Any]],
    reasons: Sequence[str],
    required_seeds: Optional[int] = None,
) -> Dict[str, Any]:
    return {
        "name": name,
        "status": status,
        "threshold": threshold,
        "required_seeds": required_seeds,
        "per_seed": [dict(row) for row in per_seed],
        "reasons": list(reasons),
    }


def _aggregate_status(
    per_seed: Sequence[Mapping[str, Any]], *, required_seeds: int
) -> str:
    if required_seeds == len(per_seed) and any(row["status"] == FAIL for row in per_seed):
        return FAIL
    if any(row["status"] == INCOMPLETE for row in per_seed):
        return INCOMPLETE
    passed = sum(1 for row in per_seed if row["status"] == PASS)
    return PASS if passed >= required_seeds else FAIL


def gate_evidence_identity(
    selection: Optional[Mapping[str, Any]],
    a_runs: Mapping[int, Mapping[str, Any]],
    b_runs: Mapping[int, Mapping[str, Any]],
    *,
    tier: Any,
    roles: Sequence[str] = ("a",),
) -> Dict[str, Any]:
    resources.check_stage_budget()
    rows: List[Dict[str, Any]] = []
    reasons: List[str] = []
    if selection is None:
        return _gate_result(
            "frozen_evidence_identity",
            status=INCOMPLETE,
            threshold="frozen seed-0 selection matching all a/b runs",
            per_seed=[],
            reasons=["selection.json is missing"],
            required_seeds=len(roles) * len(protocol.SEEDS),
        )

    winner = (selection.get("winner_as_a") or {})
    selected_lr = selection.get("selected_learning_rate")
    table = {"a": a_runs, "b": b_runs}
    for seed in protocol.SEEDS:
        for role in roles:
            evidence = table[role].get(seed)
            if evidence is None:
                rows.append(
                    {"seed": seed, "repeat_role": role, "status": INCOMPLETE, "reason": f"missing {role}-run"}
                )
                reasons.append(f"seed {seed}/{role}: evidence missing")
                continue
            problems: List[str] = []
            cfg = evidence["config"]
            data_id = evidence.get("data_identity") or {}
            graph_id = evidence.get("graph_identity") or {}
            binding = evidence.get("plan_binding") or {}
            if float(cfg.learning_rate) != float(selected_lr):
                problems.append(
                    f"learning_rate {cfg.learning_rate} != selected {selected_lr}"
                )
            if evidence.get("dataset") != selection.get("dataset"):
                problems.append("dataset mismatch with selection")
            if cfg.graph_mode != selection.get("graph_mode") or cfg.shuffle_seed != selection.get("shuffle_seed"):
                problems.append("graph_mode/shuffle_seed mismatch with selection")
            for key, sel_key in (
                ("source_sha256", "data_sha256"),
                ("node_keys_sha256", "keys_sha256"),
            ):
                if data_id.get(key) != selection.get(sel_key):
                    problems.append(f"data {key} mismatch with selection")
            for key in ("source_edges_sha256", "exec_edges_sha256", "coverage_sha256"):
                if graph_id.get(key) != selection.get(key):
                    problems.append(f"graph {key} mismatch with selection")
            if binding.get("plan_sha256") != selection.get("plan_sha256"):
                problems.append("plan_sha256 mismatch with selection")
            bound_tier = binding.get("tier")
            bound_tier_id = (
                bound_tier.get("id")
                if isinstance(bound_tier, Mapping)
                else getattr(bound_tier, "id", binding.get("tier_id", ""))
            )
            if str(bound_tier_id) != str(selection.get("tier_id")):
                problems.append("tier_id mismatch with selection")
            if seed == 0 and role == "a":
                if winner.get("run_id") and evidence.get("run_id") != winner.get("run_id"):
                    problems.append(
                        f"seed 0/a run_id {evidence.get('run_id')!r} does not match selection winner_as_a {winner.get('run_id')!r}"
                    )
            rows.append(
                {
                    "seed": seed,
                    "repeat_role": role,
                    "run_id": evidence.get("run_id"),
                    "status": FAIL if problems else PASS,
                    "problems": problems,
                }
            )
            reasons.extend(f"seed {seed}/{role}: {msg}" for msg in problems)

    required = len(roles) * len(protocol.SEEDS)
    status = _aggregate_status(rows, required_seeds=required)
    return _gate_result(
        "frozen_evidence_identity",
        status=status,
        threshold="all required trajectories share data, graph, coverage, tier and selected learning_rate",
        per_seed=rows,
        reasons=reasons,
        required_seeds=required,
    )


def gate_completeness(
    a_runs: Mapping[int, Mapping[str, Any]],
    b_runs: Mapping[int, Mapping[str, Any]],
    *,
    tier: Any,
    roles: Sequence[str] = ("a", "b"),
) -> Dict[str, Any]:
    resources.check_stage_budget()
    required_epoch_count = int(tier.epochs)
    diagnostics = tuple(int(v) for v in tier.diagnostic_epochs)
    table = {"a": a_runs, "b": b_runs}
    rows: List[Dict[str, Any]] = []
    reasons: List[str] = []

    for seed in protocol.SEEDS:
        for role in roles:
            evidence = table[role].get(seed)
            if evidence is None:
                rows.append({"seed": seed, "repeat_role": role, "status": INCOMPLETE, "reason": f"no {role}-run"})
                reasons.append(f"seed {seed}/{role}: missing")
                continue
            problems: List[str] = []
            incomplete: List[str] = []
            if evidence.get("state") != "completed":
                incomplete.append(f"run state is {evidence.get('state')!r}")
            controls = evidence.get("protocol_controls") or {}
            if controls.get("complete") is not True or evidence["config"].deviations(tier=tier):
                incomplete.append("incomplete protocol controls")
            records = ((evidence.get("history") or {}).get("epochs")) or []
            if not records:
                incomplete.append("history epochs missing")
            else:
                if len(records) != required_epoch_count:
                    incomplete.append(
                        f"history has {len(records)} epochs, expected {required_epoch_count}"
                    )
                epochs = [int(rec.get("epoch", -1)) for rec in records]
                if epochs != list(range(1, len(records) + 1)):
                    problems.append("history epochs are not contiguous 1..N")
                for rec in records:
                    for key in (
                        "validation_MSE",
                        "validation_MAE",
                        "online_train_loss_mixed_parameters",
                        "pre_clip_norm_max",
                        "wall_seconds",
                    ):
                        if not _finite(rec.get(key)):
                            problems.append(f"epoch {rec.get('epoch')} non-finite {key}")
                            break
                    if _finite(rec.get("validation_MSE")) and float(rec["validation_MSE"]) < 0:
                        problems.append(f"epoch {rec.get('epoch')} negative validation_MSE")

            scores = evidence.get("scores") or {}
            init_block = scores.get("init")
            best_block = scores.get("best")
            diag_map = scores.get("diagnostic_epochs") or {}
            if not isinstance(init_block, dict) or not isinstance(best_block, dict):
                incomplete.append("missing init or best fixed score block")
            else:
                for name, block in [("init", init_block), ("best", best_block)]:
                    for key in ("MSE", "MAE"):
                        for split in ("train", "validation"):
                            val = (block.get(split) or {}).get(key)
                            if not _finite(val) or float(val) < 0:
                                problems.append(f"{name}.{split}.{key} invalid: {val!r}")
            for d_ep in diagnostics:
                if str(d_ep) not in diag_map:
                    incomplete.append(f"missing diagnostic epoch {d_ep} score")

            if evidence.get("validation_prediction") is None or evidence.get("validation_gold") is None:
                incomplete.append("saved validation prediction or labels missing")

            row_status = FAIL if problems else (INCOMPLETE if incomplete else PASS)
            rows.append(
                {
                    "seed": seed,
                    "repeat_role": role,
                    "run_id": evidence.get("run_id"),
                    "status": row_status,
                    "problems": problems,
                    "incomplete": incomplete,
                }
            )
            reasons.extend(f"seed {seed}/{role}: {msg}" for msg in incomplete)
            reasons.extend(f"seed {seed}/{role}: {msg}" for msg in problems)

    required = len(roles) * len(protocol.SEEDS)
    return _gate_result(
        "complete_and_finite_trajectories",
        status=_aggregate_status(rows, required_seeds=required),
        threshold=f"every required {'/'.join(roles)} run completes {required_epoch_count} finite epochs",
        per_seed=rows,
        reasons=reasons,
        required_seeds=required,
    )


def gate_learning(a_runs: Mapping[int, Mapping[str, Any]]) -> Dict[str, Any]:
    resources.check_stage_budget()
    rows: List[Dict[str, Any]] = []
    reasons: List[str] = []
    for seed in protocol.SEEDS:
        evidence = a_runs.get(seed)
        if evidence is None:
            rows.append({"seed": seed, "status": INCOMPLETE, "reason": "no a-run"})
            reasons.append(f"seed {seed}: missing")
            continue
        scores = evidence.get("scores") or {}
        init = scores.get("init") or {}
        best = scores.get("best") or {}
        values: Dict[str, Any] = {}
        incomplete: List[str] = []
        for split in ("train", "validation"):
            initial = (init.get(split) or {}).get("MSE")
            selected = (best.get(split) or {}).get("MSE")
            if not _finite(initial) or not _finite(selected):
                incomplete.append(f"{split} MSE missing")
                values[f"{split}_reduction"] = None
                continue
            initial_val = float(initial)
            if initial_val == 0.0:
                incomplete.append(f"{split} initial MSE is 0")
                values[f"{split}_reduction"] = None
                continue
            values[f"{split}_reduction"] = (initial_val - float(selected)) / initial_val
            values[f"{split}_initial_MSE"] = initial_val
            values[f"{split}_best_MSE"] = float(selected)
        if incomplete:
            status = INCOMPLETE
        else:
            train_ok = values["train_reduction"] >= protocol.LEARNING_TRAIN_REDUCTION
            val_ok = values["validation_reduction"] >= protocol.LEARNING_VAL_REDUCTION
            status = PASS if (train_ok and val_ok) else FAIL
            if status == FAIL:
                reasons.append(
                    f"seed {seed}: train_red={values['train_reduction']:.6g}, val_red={values['validation_reduction']:.6g}"
                )
        rows.append(
            {"seed": seed, "run_id": evidence.get("run_id"), "status": status, "values": values, "incomplete": incomplete}
        )
    return _gate_result(
        "definite_learning",
        status=_aggregate_status(rows, required_seeds=protocol.MIN_PASSING_SEEDS),
        threshold={
            "train_MSE_reduction": protocol.LEARNING_TRAIN_REDUCTION,
            "validation_MSE_reduction": protocol.LEARNING_VAL_REDUCTION,
            "required_seeds": protocol.MIN_PASSING_SEEDS,
        },
        per_seed=rows,
        reasons=reasons,
        required_seeds=protocol.MIN_PASSING_SEEDS,
    )


def gate_beyond_zero(a_runs: Mapping[int, Mapping[str, Any]]) -> Dict[str, Any]:
    resources.check_stage_budget()
    rows: List[Dict[str, Any]] = []
    reasons: List[str] = []
    for seed in protocol.SEEDS:
        evidence = a_runs.get(seed)
        if evidence is None:
            rows.append({"seed": seed, "status": INCOMPLETE, "reason": "no a-run"})
            reasons.append(f"seed {seed}: missing")
            continue
        baselines = (evidence.get("baselines") or {}).get("scores") or {}
        zero_mae = (baselines.get("Zero") or {}).get("MAE")
        model_mae = ((evidence.get("validation_metrics") or {}).get("best") or {}).get("MAE")
        if not _finite(zero_mae) or not _finite(model_mae):
            rows.append({"seed": seed, "run_id": evidence.get("run_id"), "status": INCOMPLETE, "reason": "Zero or model MAE missing"})
            reasons.append(f"seed {seed}: Zero or validation MAE missing")
            continue
        zero_val = float(zero_mae)
        if zero_val == 0.0:
            rows.append({"seed": seed, "run_id": evidence.get("run_id"), "status": INCOMPLETE, "reason": "Zero MAE is 0"})
            reasons.append(f"seed {seed}: Zero MAE is 0")
            continue
        improvement = (zero_val - float(model_mae)) / zero_val
        status = PASS if improvement >= protocol.ZERO_MAE_IMPROVEMENT else FAIL
        if status == FAIL:
            reasons.append(f"seed {seed}: improvement {improvement:.6g} < {protocol.ZERO_MAE_IMPROVEMENT}")
        rows.append(
            {
                "seed": seed,
                "run_id": evidence.get("run_id"),
                "status": status,
                "model_MAE": float(model_mae),
                "zero_MAE": zero_val,
                "improvement": improvement,
            }
        )
    return _gate_result(
        "beyond_zero_baseline",
        status=_aggregate_status(rows, required_seeds=protocol.MIN_PASSING_SEEDS),
        threshold={
            "validation_MAE_improvement_over_Zero": protocol.ZERO_MAE_IMPROVEMENT,
            "required_seeds": protocol.MIN_PASSING_SEEDS,
        },
        per_seed=rows,
        reasons=reasons,
        required_seeds=protocol.MIN_PASSING_SEEDS,
    )


def gate_budget_tail(a_runs: Mapping[int, Mapping[str, Any]], *, tier: Any) -> Dict[str, Any]:
    resources.check_stage_budget()
    total_epochs = int(tier.epochs)
    cutoff_epoch = int(tier.tail_start_epoch)
    full_epoch = int(tier.tail_end_epoch)
    rows: List[Dict[str, Any]] = []
    reasons: List[str] = []

    for seed in protocol.SEEDS:
        evidence = a_runs.get(seed)
        if evidence is None:
            rows.append({"seed": seed, "status": INCOMPLETE, "reason": "no a-run"})
            reasons.append(f"seed {seed}: missing")
            continue
        history = ((evidence.get("history") or {}).get("epochs")) or []
        epochs = [int(rec.get("epoch", -1)) for rec in history]
        values = [rec.get("validation_MSE") for rec in history]
        if len(history) != total_epochs or epochs != list(range(1, total_epochs + 1)) or not all(_finite(v) for v in values):
            rows.append({"seed": seed, "run_id": evidence.get("run_id"), "status": INCOMPLETE, "epochs": len(history)})
            reasons.append(f"seed {seed}: incomplete validation history ({len(history)}/{total_epochs})")
            continue
        before = min(float(v) for v in values[:cutoff_epoch])
        full = min(float(v) for v in values[:full_epoch])
        if before == 0.0 and full == 0.0:
            relative = 0.0
        elif before == 0.0:
            rows.append({"seed": seed, "run_id": evidence.get("run_id"), "status": FAIL, "before": before, "full": full})
            reasons.append(f"seed {seed}: inconsistent zero before vs positive full minimum")
            continue
        else:
            relative = (before - full) / max(protocol.BUDGET_TAIL_FLOOR, before)
        status = PASS if relative <= protocol.BUDGET_TAIL_RELATIVE else FAIL
        if status == FAIL:
            reasons.append(f"seed {seed}: tail relative drop {relative:.6g} > {protocol.BUDGET_TAIL_RELATIVE}")
        rows.append(
            {
                "seed": seed,
                "run_id": evidence.get("run_id"),
                "status": status,
                "before": before,
                "full": full,
                "cutoff_epoch": cutoff_epoch,
                "full_budget_epoch": full_epoch,
                "relative": relative,
            }
        )
    return _gate_result(
        "budget_tail_stability",
        status=_aggregate_status(rows, required_seeds=protocol.MIN_PASSING_SEEDS),
        threshold={
            "relative": protocol.BUDGET_TAIL_RELATIVE,
            "best_through_epoch": cutoff_epoch,
            "full_budget_epoch": full_epoch,
            "required_seeds": protocol.MIN_PASSING_SEEDS,
        },
        per_seed=rows,
        reasons=reasons,
        required_seeds=protocol.MIN_PASSING_SEEDS,
    )


def gate_baseline_compatibility(a_runs: Mapping[int, Mapping[str, Any]]) -> Dict[str, Any]:
    resources.check_stage_budget()
    rows: List[Dict[str, Any]] = []
    reasons: List[str] = []
    first_scores = None
    for seed in protocol.SEEDS:
        evidence = a_runs.get(seed)
        if evidence is None:
            rows.append({"seed": seed, "status": INCOMPLETE, "reason": "no a-run"})
            reasons.append(f"seed {seed}: missing")
            continue
        baselines = evidence.get("baselines") or {}
        scores = baselines.get("scores") or {}
        if not scores or "Zero" not in scores or "LastValue" not in scores:
            rows.append({"seed": seed, "run_id": evidence.get("run_id"), "status": INCOMPLETE})
            reasons.append(f"seed {seed}: naive validation baselines incomplete")
            continue
        if first_scores is None:
            first_scores = scores
            rows.append({"seed": seed, "run_id": evidence.get("run_id"), "status": PASS})
        else:
            diffs = []
            for base_name in ("Zero", "LastValue", "WindowMean6", "TrainMean27", "SeasonalNaive12"):
                b0 = float((first_scores.get(base_name) or {}).get("MAE", 0.0))
                b1 = float((scores.get(base_name) or {}).get("MAE", 0.0))
                if abs(b0 - b1) > 1e-12:
                    diffs.append(base_name)
            status = FAIL if diffs else PASS
            if diffs:
                reasons.append(f"seed {seed}: baseline validation divergence on {diffs}")
            rows.append({"seed": seed, "run_id": evidence.get("run_id"), "status": status, "divergent_baselines": diffs})

    return _gate_result(
        "baseline_compatibility",
        status=_aggregate_status(rows, required_seeds=len(protocol.SEEDS)),
        threshold="identical naive/ridge validation baseline scores on identical data",
        per_seed=rows,
        reasons=reasons,
        required_seeds=len(protocol.SEEDS),
    )


def gate_reproducibility(
    a_runs: Mapping[int, Mapping[str, Any]],
    b_runs: Mapping[int, Mapping[str, Any]],
) -> Dict[str, Any]:
    resources.check_stage_budget()
    rows: List[Dict[str, Any]] = []
    reasons: List[str] = []
    for seed in protocol.SEEDS:
        a_ev = a_runs.get(seed)
        b_ev = b_runs.get(seed)
        if a_ev is None or b_ev is None:
            rows.append(
                {
                    "seed": seed,
                    "status": INCOMPLETE,
                    "reason": "missing a or b run",
                }
            )
            reasons.append(f"seed {seed}: missing repetition pair")
            continue
        if a_ev.get("state") != "completed" or b_ev.get("state") != "completed":
            rows.append({"seed": seed, "status": INCOMPLETE, "reason": "pair has unfinished run"})
            reasons.append(f"seed {seed}: pair incomplete")
            continue
        comp = checks.compare_runs(Path(a_ev["run_dir"]), Path(b_ev["run_dir"]), tolerance=protocol.REPETITION_TOLERANCE)
        norm_diff = float(comp["max_normalized_validation_mae_diff"])
        status = PASS if comp["passed"] else FAIL
        if status == FAIL:
            reasons.extend(f"seed {seed}: {msg}" for msg in comp.get("reasons", ()))
        rows.append(
            {
                "seed": seed,
                "a_run_id": a_ev.get("run_id"),
                "b_run_id": b_ev.get("run_id"),
                "status": status,
                "max_normalized_validation_mae_diff": norm_diff,
                "validation_prediction_max_abs_diff": comp.get("validation_prediction_max_abs_diff"),
                "same_condition": comp.get("same_condition"),
            }
        )
    return _gate_result(
        "a_vs_b_reproducibility",
        status=_aggregate_status(rows, required_seeds=len(protocol.SEEDS)),
        threshold={
            "max_normalized_validation_mae_diff": protocol.REPETITION_TOLERANCE,
            "required_seeds": len(protocol.SEEDS),
        },
        per_seed=rows,
        reasons=reasons,
        required_seeds=len(protocol.SEEDS),
    )


def _resolve_gru_reference_mse(gru_reference: Optional[Any]) -> Optional[float]:
    if gru_reference is None:
        return None
    if isinstance(gru_reference, (int, float)) and not isinstance(gru_reference, bool):
        val = float(gru_reference)
        if not math.isfinite(val) or val < 0:
            raise protocol.ProtocolError(f"invalid numeric --gru-reference MSE: {gru_reference!r}")
        return val
    text = str(gru_reference).strip()
    try:
        val = float(text)
        if math.isfinite(val) and val >= 0:
            return val
    except ValueError:
        pass
    ref_path = Path(text)
    if not ref_path.is_file():
        raise protocol.ProtocolError(f"--gru-reference file not found: {ref_path}")
    payload = artifacts.read_json(ref_path)
    # 支持直接传入 run_dir/metrics.json 或包含 validation_MSE 的摘要 JSON
    candidates = [
        payload.get("validation_MSE"),
        ((payload.get("validation") or {}).get("best") or {}).get("MSE"),
        ((payload.get("best") or {}).get("validation") or {}).get("MSE"),
        (payload.get("control_trigger") or {}).get("gru_validation_mse"),
    ]
    for candidate in candidates:
        if _finite(candidate) and float(candidate) >= 0:
            return float(candidate)
    raise protocol.ProtocolError(
        f"cannot extract validation_MSE from --gru-reference file {ref_path}"
    )


def evaluate_control_trigger(
    a_runs: Mapping[int, Mapping[str, Any]],
    *,
    gru_reference: Optional[Any] = None,
    learning_ready: bool = False,
) -> Dict[str, Any]:
    """仅基于验证集原始单位 MSE 评估是否触发 no_edge 与 shuffled 对照。"""
    resources.check_stage_budget()
    val_mses: List[float] = []
    last_val_mses: List[float] = []
    for seed in protocol.SEEDS:
        ev = a_runs.get(seed)
        if ev is None or ev.get("state") != "completed":
            return {
                "status": INCOMPLETE,
                "learning_ready": bool(learning_ready),
                "gap_within_threshold": False,
                "triggered": False,
                "test_labels_used": False,
                "reason": f"seed {seed} a-run is missing or incomplete",
            }
        best_val = ((ev.get("validation_metrics") or {}).get("best") or {}).get("MSE")
        last_val = (((ev.get("baselines") or {}).get("scores") or {}).get("LastValue") or {}).get("MSE")
        if not _finite(best_val) or not _finite(last_val):
            return {
                "status": INCOMPLETE,
                "learning_ready": bool(learning_ready),
                "gap_within_threshold": False,
                "triggered": False,
                "test_labels_used": False,
                "reason": f"seed {seed} missing validation MSE or LastValue reference",
            }
        val_mses.append(float(best_val))
        last_val_mses.append(float(last_val))

    stats = protocol.summary_statistics(val_mses)
    lastvalue_mse = float(last_val_mses[0])
    gru_mse = _resolve_gru_reference_mse(gru_reference)
    candidates: Dict[str, float] = {"LastValue": lastvalue_mse}
    if gru_mse is not None:
        candidates["GRU"] = gru_mse
    best_ref_name = min(candidates, key=lambda key: (candidates[key], key))
    best_ref_mse = float(candidates[best_ref_name])

    evolve_mean = float(stats["mean"])
    evolve_median = float(stats["median"])
    denom = max(1e-12, best_ref_mse)
    rel_gap_mean = (evolve_mean - best_ref_mse) / denom
    rel_gap_median = (evolve_median - best_ref_mse) / denom
    gap_within_threshold = bool(
        rel_gap_mean <= protocol.CONTROL_TRIGGER_GAP_THRESHOLD
        or rel_gap_median <= protocol.CONTROL_TRIGGER_GAP_THRESHOLD
    )
    triggered = bool(learning_ready and gap_within_threshold)
    return {
        "status": PASS,
        "test_labels_used": False,
        "metric": "validation_original_MSE",
        "relative_gap_threshold": protocol.CONTROL_TRIGGER_GAP_THRESHOLD,
        "learning_ready": bool(learning_ready),
        "gap_within_threshold": gap_within_threshold,
        "evolvegcnh_a_seed_validation_MSEs": val_mses,
        "evolvegcnh_mean_validation_MSE": evolve_mean,
        "evolvegcnh_median_validation_MSE": evolve_median,
        "reference_validation_MSEs": candidates,
        "best_reference_model": best_ref_name,
        "best_reference_validation_MSE": best_ref_mse,
        "relative_gap_mean": float(rel_gap_mean),
        "relative_gap_median": float(rel_gap_median),
        "triggered": triggered,
        "recommended_controls": (
            ["no_edge", "shuffled(shuffle_seed=0,1,2)"] if triggered else []
        ),
    }


def diagnose_block(
    *,
    selection_path: Path,
    a_dirs: Mapping[int, Path],
    b_dirs: Optional[Mapping[int, Path]] = None,
    gru_reference: Optional[Any] = None,
    ledger_path: Optional[Path] = None,
    batch_id: Optional[str] = None,
) -> Dict[str, Any]:
    from . import plan as ev_plan
    from . import stages as ev_stages

    selection = artifacts.read_json(Path(selection_path))
    tier = _TierPayload(selection["tier"])
    a_runs = {int(seed): checks.load_run_evidence(Path(path)) for seed, path in a_dirs.items()}
    b_runs = {
        int(seed): checks.load_run_evidence(Path(path))
        for seed, path in (b_dirs or {}).items()
    }

    a_gate_bundle = ev_stages.a_stage_gates(
        selection=selection, a_runs=a_runs, tier=tier
    )
    b_identity = gate_evidence_identity(selection, a_runs, b_runs, tier=tier, roles=("b",))
    b_complete = gate_completeness(a_runs, b_runs, tier=tier, roles=("b",))
    repro = gate_reproducibility(a_runs, b_runs)

    # 计划对象重建，供 stages 决策下阶段允许动作
    sample_run = next(iter(a_runs.values()))
    binding = sample_run["plan_binding"]
    resolved_plan = binding["plan"]
    remaining = None
    if ledger_path is not None:
        ledger = resources.Ledger(
            Path(ledger_path),
            batch_id=batch_id or resources.T008_EVOLVEGCNH_BATCH_ID,
            require_existing=True,
        )
        remaining = ledger.remaining_seconds()

    decision = ev_stages.evaluate_next_stage(
        selection=selection,
        a_runs=a_runs,
        b_runs=b_runs,
        resolved_plan=resolved_plan,
        tier=resolved_plan.tier(tier.id),
        remaining_budget_seconds=remaining,
    )
    all_b_ok = (
        b_identity["status"] == PASS
        and b_complete["status"] == PASS
        and repro["status"] == PASS
    )
    learning_ready = bool(a_gate_bundle["status"] == PASS and all_b_ok)
    control_trigger = evaluate_control_trigger(
        a_runs, gru_reference=gru_reference, learning_ready=learning_ready
    )

    payload = {
        "scientific_version": selection["scientific_version"],
        "artifact_format_version": protocol.ARTIFACT_FORMAT_VERSION,
        "test_labels_used": False,
        "dataset": selection["dataset"],
        "mode": selection["mode"],
        "graph_mode": selection["graph_mode"],
        "shuffle_seed": selection["shuffle_seed"],
        "tier_id": tier.id,
        "learning_ready": learning_ready,
        "a_stage": a_gate_bundle,
        "b_stage": {
            "identity": b_identity,
            "completeness": b_complete,
            "reproducibility": repro,
        },
        "stage_decision": decision,
        "control_trigger": control_trigger,
    }
    return payload
