"""T012 validation gates: completeness, init pairing, repetition and learning."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from benchmark.nograph_baseline import metrics as p01_metrics

from .. import diagnostics as t008_diagnostics
from . import data as ab_data
from . import evidence as ab_evidence
from . import protocol as ab_protocol

HISTORY_FIELDS = (
    "epoch",
    "updates",
    "validation_MSE",
    "validation_MAE",
    "online_train_loss_mixed_parameters",
    "clipped_updates",
    "pre_clip_norm_max",
    "wall_seconds",
)

EXTRA_HISTORY_FIELDS = (
    "topk_saturation",
    "validation_prediction_link",
    "initial_weight_grad_norm_pre_clip",
)


def _finite(value: Any) -> bool:
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _overall(rows: Sequence[Mapping[str, Any]], *, required: Optional[int] = None) -> str:
    statuses = [str(r.get("status")) for r in rows]
    if any(s == "fail" for s in statuses):
        return "fail"
    if any(s != "pass" for s in statuses):
        return "incomplete"
    if required is not None and len(statuses) < int(required):
        return "incomplete"
    return "pass"


def _row(trajectory_id: str, status: str, problems: Sequence[str], incomplete: Sequence[str], **extra: Any) -> Dict[str, Any]:
    row = {
        "trajectory_id": trajectory_id,
        "status": status,
        "problems": list(problems),
        "incomplete": list(incomplete),
    }
    row.update(extra)
    return row


def check_history(data: Mapping[str, Any], *, config: ab_protocol.AblationConfig) -> Dict[str, Any]:
    """Reconstruct completeness, finiteness, best-epoch selection and gradient records."""
    problems: List[str] = []
    incomplete: List[str] = []
    history = list(data.get("history") or [])
    updates = list(data.get("updates") or [])
    status = data.get("status") or {}
    metrics = data.get("metrics") or {}
    epochs = int(config.epochs)

    trajectory_id = str(data.get("trajectory_id"))
    matrix = data.get("matrix") or {}
    identity = data.get("identity") or {}
    attempt_config = data.get("config") or {}
    if matrix.get("trajectory_id") not in (None, trajectory_id):
        problems.append(
            f"matrix trajectory_id {matrix.get('trajectory_id')!r} != delivery path "
            f"{trajectory_id!r} (copied or mislabelled trajectory)"
        )
    if identity.get("trajectory_id") not in (None, trajectory_id):
        problems.append(
            f"identity trajectory_id {identity.get('trajectory_id')!r} != {trajectory_id!r}"
        )
    if attempt_config.get("trajectory_id") not in (None, trajectory_id):
        problems.append("attempt config trajectory_id differs from the delivery path")
    for field in ("model_seed", "repeat_role", "branch", "graph_seed", "learning_rate", "epochs"):
        if field in matrix and field in identity and matrix.get(field) != identity.get(field):
            problems.append(f"matrix/identity field {field} differs")

    if status.get("state") != "completed":
        incomplete.append(f"state={status.get('state')!r} is not completed")
    if int(status.get("completed_epoch", 0)) != epochs:
        incomplete.append(
            f"completed_epoch={status.get('completed_epoch')!r} != {epochs}"
        )
    if int(status.get("updates", -1)) != epochs * ab_protocol.UPDATES_PER_EPOCH:
        incomplete.append(
            f"updates={status.get('updates')!r} != {epochs * ab_protocol.UPDATES_PER_EPOCH}"
        )
    if len(history) != epochs:
        incomplete.append(f"history has {len(history)} records, expected {epochs}")
    if len(updates) != epochs:
        incomplete.append(f"gradient records have {len(updates)} entries, expected {epochs}")

    expected_epochs = list(range(1, min(len(history), epochs) + 1))
    seen_epochs = [int(record.get("epoch", -1)) for record in history]
    if seen_epochs != expected_epochs:
        problems.append("history epochs are not contiguous starting at 1")

    for index, record in enumerate(history):
        for field in HISTORY_FIELDS:
            if field not in record:
                problems.append(f"history[{index}] missing {field}")
        for field in (
            "validation_MSE",
            "validation_MAE",
            "online_train_loss_mixed_parameters",
            "pre_clip_norm_max",
            "wall_seconds",
            "initial_weight_grad_norm_pre_clip",
        ):
            if field in record and not _finite(record.get(field)):
                problems.append(f"history[{index}].{field} is not finite")
        if "validation_MSE" in record and _finite(record.get("validation_MSE")) and float(record["validation_MSE"]) < 0:
            problems.append(f"history[{index}].validation_MSE is negative")
        if "clipped_updates" in record and record["clipped_updates"] not in (0, 1, True, False):
            problems.append(f"history[{index}].clipped_updates is not 0/1")
        for field in EXTRA_HISTORY_FIELDS:
            if field not in record:
                problems.append(f"history[{index}] missing T012 field {field}")
        topk = record.get("topk_saturation") or {}
        if not isinstance(topk, Mapping) or not topk:
            problems.append(f"history[{index}] has no TopK saturation diagnostic")
        else:
            for split in ("train", "validation"):
                block = topk.get(split) or {}
                if not block or int(block.get("calls", 0)) <= 0:
                    problems.append(f"history[{index}].topk_saturation.{split} empty")
                elif not block.get("all_selected_six", False):
                    problems.append(f"history[{index}] TopK did not select six nodes ({split})")
                elif block.get("all_finite") is not True:
                    problems.append(f"history[{index}] TopK scores are not finite ({split})")
        link = record.get("validation_prediction_link") or {}
        if not link.get("sha256"):
            problems.append(f"history[{index}] has no validation prediction link")

    for index, (record, gradient) in enumerate(zip(history, updates)):
        if int(record.get("epoch", -1)) != int(gradient.get("epoch", -2)):
            problems.append(f"gradient record {index} epoch differs from history")
        if int(gradient.get("update", -1)) != int(record.get("updates", -2)):
            problems.append(f"gradient record {index} update differs from history")
        if int(gradient.get("update", -1)) != index + 1:
            problems.append(f"gradient record {index} is not exactly one update per epoch")
        if int(gradient.get("window_count", -1)) != 19:
            problems.append(f"gradient record {index} window_count is not 19")
        if gradient.get("pre_clip_norm") != record.get("pre_clip_norm_max"):
            problems.append(f"gradient record {index} pre-clip norm differs from history")
        if bool(gradient.get("clipped")) != bool(record.get("clipped_updates")):
            problems.append(f"gradient record {index} clipping decision differs from history")
        if gradient.get("train_loss_scaled") != record.get("online_train_loss_mixed_parameters"):
            problems.append(f"gradient record {index} training loss differs from history")
        for field in ("train_loss_scaled", "pre_clip_norm", "initial_weight_grad_norm_pre_clip"):
            if field in gradient and not _finite(gradient.get(field)):
                problems.append(f"gradient record {index}.{field} is not finite")

    best_from_history: Optional[int] = None
    if history:
        values = [float(r["validation_MSE"]) for r in history if _finite(r.get("validation_MSE"))]
        if len(values) == len(history):
            minimum = min(values)
            best_from_history = values.index(minimum) + 1  # earliest exact tie
    metrics_best = metrics.get("best") or {}
    best_epoch = metrics_best.get("epoch")
    if best_from_history is None:
        incomplete.append("cannot reconstruct earliest minimum validation MSE epoch")
    elif int(best_epoch) != int(best_from_history):
        problems.append(
            f"selected best epoch {best_epoch!r} != earliest minimum-MSE epoch {best_from_history}"
        )
    if best_epoch is not None and history:
        record = history[int(best_epoch) - 1]
        if float(record["validation_MSE"]) != float((metrics_best.get("validation") or {}).get("MSE", float("nan"))):
            problems.append("selected best validation MSE differs from its history record")
        link = record.get("validation_prediction_link") or {}
        score_validation = (data.get("scores") or {}).get("best", {}).get("validation", {})
        if _finite(score_validation.get("MSE")):
            if float(score_validation["MSE"]) != float(metrics_best.get("validation", {}).get("MSE", float("nan"))):
                problems.append("scores.best validation MSE differs from metrics.best")
    if not (data.get("scores") or {}).get("init"):
        incomplete.append("scores.json has no fixed-parameter init evaluation")
    if not (data.get("scores") or {}).get("best"):
        incomplete.append("scores.json has no fixed-parameter best evaluation")
    init_digest = (data.get("init_digest_doc") or {}).get("sha256")
    if not init_digest:
        incomplete.append("init-digest.json has no sha256")

    status_value = "pass" if not problems and not incomplete else ("fail" if problems else "incomplete")
    return {
        "trajectory_id": data.get("trajectory_id"),
        "status": status_value,
        "problems": problems,
        "incomplete": incomplete,
        "best_epoch_from_history": best_from_history,
        "init_digest": init_digest,
    }


def gate_completeness(
    delivery: Path, specs: Sequence[ab_protocol.TrajectorySpec], config: ab_protocol.AblationConfig
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for spec in specs:
        attempts = ab_evidence.list_attempts(delivery, spec.trajectory_id)
        if not attempts:
            rows.append(_row(spec.trajectory_id, "incomplete", [], ["no attempt exists"]))
            continue
        complete = ab_evidence.find_completed_attempt(
            delivery, spec.trajectory_id, epochs=config.epochs
        )
        if complete is None:
            rows.append(
                _row(
                    spec.trajectory_id,
                    "incomplete",
                    [],
                    [f"no completed attempt among {attempts}"],
                )
            )
            continue
        data = ab_evidence.load_attempt(delivery, spec.trajectory_id, complete)
        checked = check_history(data, config=config)
        rows.append(
            _row(
                spec.trajectory_id,
                checked["status"],
                checked["problems"],
                checked["incomplete"],
                attempt=complete,
                best_epoch_from_history=checked["best_epoch_from_history"],
                init_digest=checked["init_digest"],
            )
        )
    missing_files = _missing_required_files(delivery, specs, config)
    for row in rows:
        for missing in missing_files.get(row["trajectory_id"], []):
            row["incomplete"].append(f"missing required file: {missing}")
            if row["status"] == "pass":
                row["status"] = "incomplete"
    overall = _overall(rows, required=len(specs))
    return {
        "name": "complete_and_finite_trajectories",
        "status": overall,
        "required": len(specs),
        "rows": rows,
        "reasons": [f"{r['trajectory_id']}: {r['problems'] + r['incomplete']}" for r in rows if r["status"] != "pass"],
    }


def _missing_required_files(
    delivery: Path, specs: Sequence[ab_protocol.TrajectorySpec], config: ab_protocol.AblationConfig
) -> Dict[str, List[str]]:
    files = ab_protocol.RUN_FILES
    out: Dict[str, List[str]] = {}
    for spec in specs:
        attempt = ab_evidence.find_completed_attempt(
            delivery, spec.trajectory_id, epochs=config.epochs
        )
        if attempt is None:
            continue
        root = ab_evidence.attempt_dir(delivery, spec.trajectory_id, attempt)
        missing: List[str] = []
        for name in (
            "config",
            "matrix",
            "identity",
            "history",
            "scores",
            "baselines",
            "preprocessing",
            "fit_diagnostics",
            "gradients",
            "init_digest",
            "status",
            "provenance",
            "best_weights",
            "last_recovery",
            "arrays",
            "graph_audit",
            "graph_exec_edges",
            "graph_edges",
            "graph_coverage",
        ):
            if not (root / files[name]).is_file():
                missing.append(files[name])
        out[spec.trajectory_id] = missing
    return out


def gate_init_pairing(
    delivery: Path, specs: Sequence[ab_protocol.TrajectorySpec], config: ab_protocol.AblationConfig
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    problems: List[str] = []
    for seed in ab_protocol.MODEL_SEEDS:
        seeds_specs = [s for s in specs if s.repeat_role == "a" and s.model_seed == seed]
        digests: Dict[str, Optional[str]] = {}
        missing = False
        for spec in seeds_specs:
            attempt = ab_evidence.find_completed_attempt(
                delivery, spec.trajectory_id, epochs=config.epochs
            )
            if attempt is None:
                digests[spec.trajectory_id] = None
                missing = True
                continue
            data = ab_evidence.load_attempt(delivery, spec.trajectory_id, attempt)
            digests[spec.trajectory_id] = (data.get("init_digest_doc") or {}).get("sha256")
        values = [v for v in digests.values() if v]
        same = len(values) == len(seeds_specs) and len(set(values)) == 1
        row_status = "incomplete" if missing else ("pass" if same else "fail")
        if not missing and not same:
            problems.append(f"model seed {seed}: a-branch init digests differ")
        rows.append({"seed": seed, "status": row_status, "digests": digests, "identical": same})
    overall = _overall(rows)
    return {
        "name": "initialization_digest_pairing",
        "status": overall,
        "rows": rows,
        "reasons": problems,
    }


def _npz_dict(path: Path) -> Dict[str, np.ndarray]:
    if not path.is_file():
        return {}
    with np.load(path, allow_pickle=False) as loaded:
        return {key: np.array(loaded[key]) for key in loaded.files}


def device_of(data: Mapping[str, Any]) -> str:
    env = (data.get("provenance") or {}).get("environment") or {}
    actual = env.get("device_actual")
    if actual in ("cpu", "cuda"):
        return str(actual)
    matrix_device = (data.get("provenance") or {}).get("device")
    return str(matrix_device or "unknown")


def device_model_of(data: Mapping[str, Any]) -> str:
    env = (data.get("provenance") or {}).get("environment") or {}
    return str(env.get("gpu_model", "unknown"))


def validation_pair_gate(
    delivery: Path, specs: Sequence[ab_protocol.TrajectorySpec], config: ab_protocol.AblationConfig
) -> Dict[str, Any]:
    """The three designated a/b validation repeats (same-backend only)."""
    by_id = {spec.trajectory_id: spec for spec in specs}
    pairs: List[Dict[str, Any]] = []
    cross_backend: List[Dict[str, Any]] = []
    for a_id, b_id in ab_protocol.repeated_pair_ids(specs):
        a_attempt = ab_evidence.find_completed_attempt(delivery, a_id, epochs=config.epochs)
        b_attempt = ab_evidence.find_completed_attempt(delivery, b_id, epochs=config.epochs)
        if a_attempt is None or b_attempt is None:
            pairs.append(
                {
                    "trajectory_a": a_id,
                    "trajectory_b": b_id,
                    "status": "incomplete",
                    "reasons": [
                        f"missing completed attempt a={a_attempt} b={b_attempt}"
                    ],
                }
            )
            continue
        a = ab_evidence.load_attempt(delivery, a_id, a_attempt)
        b = ab_evidence.load_attempt(delivery, b_id, b_attempt)
        a_mae = float(((a.get("metrics") or {}).get("validation") or {}).get("best", {}).get("MAE", float("nan")))
        b_mae = float(((b.get("metrics") or {}).get("validation") or {}).get("best", {}).get("MAE", float("nan")))
        a_arrays = _npz_dict(Path(a["run_dir"]) / "arrays.npz")
        b_arrays = _npz_dict(Path(b["run_dir"]) / "arrays.npz")
        a_pred = a_arrays.get("validation_prediction")
        b_pred = b_arrays.get("validation_prediction")
        max_abs = None
        if a_pred is not None and b_pred is not None:
            if a_pred.shape == b_pred.shape:
                max_abs = float(np.max(np.abs(a_pred - b_pred))) if a_pred.size else 0.0
            else:
                max_abs = float("inf")
        device_a = device_of(a)
        device_b = device_of(b)
        model_a = device_model_of(a)
        model_b = device_model_of(b)
        same_backend = device_a == device_b and device_a in ("cpu", "cuda")
        if not same_backend:
            cross_backend.append(
                {
                    "trajectory_a": a_id,
                    "trajectory_b": b_id,
                    "devices": [device_a, device_b],
                    "device_models": [model_a, model_b],
                    "status": "cross_backend_reported_separately",
                }
            )
            pairs.append(
                {
                    "trajectory_a": a_id,
                    "trajectory_b": b_id,
                    "status": "fail",
                    "same_backend": False,
                    "devices": [device_a, device_b],
                    "device_models": [model_a, model_b],
                    "reasons": ["cross CPU/CUDA comparison cannot satisfy the same-backend repeat gate"],
                }
            )
            continue
        tolerance = (
            ab_protocol.REPETITION_TOLERANCE_CUDA
            if device_a == "cuda"
            else ab_protocol.REPETITION_TOLERANCE_CPU
        )
        if not (math.isfinite(a_mae) and math.isfinite(b_mae)):
            norm_diff = float("inf")
        else:
            norm_diff = abs(a_mae - b_mae) / max(1.0, a_mae, b_mae)
        passed = norm_diff <= tolerance and max_abs is not None and math.isfinite(max_abs)
        pairs.append(
            {
                "trajectory_a": a_id,
                "trajectory_b": b_id,
                "attempt_a": a_attempt,
                "attempt_b": b_attempt,
                "a_MAE": a_mae,
                "b_MAE": b_mae,
                "normalized_MAE_diff": norm_diff,
                "max_abs_prediction_diff": max_abs,
                "tolerance": tolerance,
                "same_backend": True,
                "devices": [device_a, device_b],
                "device_models": [model_a, model_b],
                "gpu_model_differs": bool(
                    device_a == "cuda" and device_b == "cuda" and model_a != model_b
                ),
                "eligible": True,
                "status": "pass" if passed else "fail",
                "reasons": [] if passed else ["validation repeat exceeds tolerance or is missing predictions"],
            }
        )
    overall = _overall(pairs, required=3)
    return {
        "name": "validation_repetition_gate",
        "status": overall,
        "pairs": pairs,
        "cross_backend_reported_separately": cross_backend,
        "reasons": [
            f"{p['trajectory_a']}/{p['trajectory_b']}: {p.get('reasons', [])}"
            for p in pairs
            if p.get("status") != "pass"
        ],
    }


def _branch_a_runs(
    delivery: Path, specs: Sequence[ab_protocol.TrajectorySpec], config: ab_protocol.AblationConfig, branch: str
) -> Dict[int, Optional[Dict[str, Any]]]:
    runs: Dict[int, Optional[Dict[str, Any]]] = {}
    for spec in specs:
        if spec.repeat_role == "a" and spec.branch == branch and (branch != "C" or spec.graph_seed == 0):
            attempt = ab_evidence.find_completed_attempt(
                delivery, spec.trajectory_id, epochs=config.epochs
            )
            runs[spec.model_seed] = (
                ab_evidence.evidence_view(
                    ab_evidence.load_attempt(delivery, spec.trajectory_id, attempt)
                )
                if attempt is not None
                else None
            )
    return runs


def _evidence_for_gate(
    delivery: Path, specs: Sequence[ab_protocol.TrajectorySpec], config: ab_protocol.AblationConfig
) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for spec in specs:
        if spec.repeat_role != "a":
            continue
        attempt = ab_evidence.find_completed_attempt(delivery, spec.trajectory_id, epochs=config.epochs)
        if attempt is None:
            continue
        out[spec.trajectory_id] = ab_evidence.evidence_view(
            ab_evidence.load_attempt(delivery, spec.trajectory_id, attempt)
        )
    return out


def _as_seed_mapping(evidence: Mapping[str, Mapping[str, Any]], seed_of: Mapping[str, int]) -> Dict[int, Dict[str, Any]]:
    return {seed_of[tid]: view for tid, view in evidence.items() if tid in seed_of}


def learning_gates(
    evidence: Mapping[str, Mapping[str, Any]], tier: Any
) -> Dict[str, Any]:
    """Apply the three P02 §5 learning gates to a seed-indexed a-run mapping."""
    a_runs = {seed: view for seed, view in evidence.items() if view is not None}
    learning = t008_diagnostics.gate_learning(a_runs)
    zero = t008_diagnostics.gate_beyond_zero(a_runs)
    tail = t008_diagnostics.gate_budget_tail(a_runs, tier=tier)
    overall = _overall(
        [{"status": g["status"]} for g in (learning, zero, tail)]
    )
    return {"status": overall, "gates": {"learning": learning, "beyond_zero": zero, "budget_tail": tail}}


def all_validation_gates(
    delivery: Path, specs: Sequence[ab_protocol.TrajectorySpec], config: ab_protocol.AblationConfig, tier: Any
) -> Dict[str, Any]:
    """Run every validation admission gate (A is gating; B/C are diagnostics)."""
    completeness = gate_completeness(delivery, specs, config)
    init_pairing = gate_init_pairing(delivery, specs, config)
    validation_pairs = validation_pair_gate(delivery, specs, config)

    a_evidence = _branch_a_runs(delivery, specs, config, "A")
    a_gates = learning_gates(a_evidence, tier)
    b_evidence = _branch_a_runs(delivery, specs, config, "B")
    b_diagnostics = learning_gates(b_evidence, tier)

    c_diagnostics: Dict[str, Any] = {}
    for graph_seed in ab_protocol.C_GRAPH_SEEDS:
        c_runs: Dict[int, Optional[Dict[str, Any]]] = {}
        for spec in specs:
            if spec.repeat_role == "a" and spec.branch == "C" and spec.graph_seed == graph_seed:
                attempt = ab_evidence.find_completed_attempt(
                    delivery, spec.trajectory_id, epochs=config.epochs
                )
                c_runs[spec.model_seed] = (
                    ab_evidence.evidence_view(
                        ab_evidence.load_attempt(delivery, spec.trajectory_id, attempt)
                    )
                    if attempt is not None
                    else None
                )
        c_diagnostics[f"C{graph_seed}"] = learning_gates(c_runs, tier)

    gate_statuses = {
        "completeness": completeness,
        "init_pairing": init_pairing,
        "validation_repetition": validation_pairs,
        "A_learning": a_gates,
    }
    overall = _overall(
        [{"status": g["status"]} for g in gate_statuses.values()]
    )
    reasons: List[str] = []
    for name, gate in gate_statuses.items():
        if gate["status"] != "pass":
            reasons.append(f"{name}: {gate.get('reasons', [])}")
    return {
        "name": "t012_validation_admission",
        "status": overall,
        "gates": gate_statuses,
        "B_diagnostics": b_diagnostics,
        "C_diagnostics": c_diagnostics,
        "reasons": reasons,
    }
