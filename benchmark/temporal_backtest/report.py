"""P02-T013 解锁后全 seed（0, 1, 2）validation/eval 开发评估报告生成器。

严格安全门控：
1. 在读取任何 ``eval`` 列之前，必须通过 :func:`verify_lock_for_report` 验证不可变的
   两折统一锁定清单 ``lock.json``（全部 6 块选模、44 条有限拟合、18 对验证重复及所有内容摘要）；
2. 仅在验证通过后显式 ``EVAL_ACCESS.arm("report", lock_sha256)`` 读取当折 ``eval`` 列
   （Fold A 最多至 2022-12，Fold B 最多至 2023-03，永远不读取 2023-07..12）；
3. 所有输出严格标注 ``evidence_role="development_backtest"`` 与 split ``eval``，严禁出现 ``test`` split；
4. 所有统计、排名变化、跨期判定及重复差均直接委托 :mod:`.checks` 纯 NumPy 实现，确保 ``recompute`` 一致。
"""

from __future__ import annotations

import io
import json
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from benchmark.nograph_baseline import protocol as p01

from . import baselines, checks, engine, ledger, matrix, protocol
from . import data as t013_data


def _read_json(path: Path) -> Any:
    target = Path(path)
    if not target.is_file():
        raise protocol.T013Blocked("missing_required_artifact", {"path": str(target)})
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise protocol.T013Error(f"{target}: unreadable JSON: {exc}") from exc


def verify_lock_for_report(config: protocol.BacktestConfig) -> Dict[str, Any]:
    """report 解锁前硬性校验 lock.json、6 块选模、18 对重复及 36 条锁定轨迹哈希。"""
    output_dir = config.output_dir
    lock_path = output_dir / protocol.DELIVERY_FILES["lock"]
    sel_summary_path = output_dir / protocol.DELIVERY_FILES["selection"]

    if not lock_path.is_file():
        raise protocol.T013Blocked(
            "lock_required_before_report",
            {"reason": f"immutable lock.json does not exist at {lock_path}; run lock first"},
        )
    lock_doc = _read_json(lock_path)
    protocol.reject_main_split_artifact(lock_doc, label="lock.json")

    lock_body = {k: v for k, v in lock_doc.items() if k not in ("lock_sha256", "locked_at")}
    expected_lock_sha = protocol.content_sha256(lock_body)
    if lock_doc.get("lock_sha256") != expected_lock_sha:
        raise protocol.T013Blocked(
            "lock_tampered",
            {"reason": "lock.json lock_sha256 mismatch (file tampered)"},
        )
    if not lock_doc.get("eval_unlocked"):
        raise protocol.T013Blocked("lock_not_unlocked", {"reason": "lock.json eval_unlocked is False"})
    if lock_doc.get("config_sha256") != protocol.content_sha256(config.science_snapshot()):
        raise protocol.T013Error("lock.json config_sha256 differs from current configuration")
    if lock_doc.get("protocol_identity_sha256") != protocol.protocol_identity_sha256():
        raise protocol.T013Error("lock.json protocol_identity_sha256 differs from current protocol document")

    rep_gate = lock_doc.get("validation_repetition_gate") or {}
    if rep_gate.get("status") != "pass" or int(rep_gate.get("passed_pairs", 0)) != protocol.LOCKED_PAIR_COUNT:
        raise protocol.T013Blocked(
            "lock_repetition_gate_invalid",
            {"reason": "lock.json validation_repetition_gate is not pass with 18 pairs"},
        )

    if not sel_summary_path.is_file():
        raise protocol.T013Blocked(
            "selection_summary_missing", {"reason": f"missing {sel_summary_path}"}
        )
    sel_summary = _read_json(sel_summary_path)
    sel_body = {k: v for k, v in sel_summary.items() if k not in ("selection_sha256", "recorded")}
    if sel_summary.get("selection_sha256") != protocol.content_sha256(sel_body):
        raise protocol.T013Blocked("selection_tampered", {"reason": "selection.json sha256 mismatch"})

    selections = lock_doc.get("selections") or {}
    if len(selections) != protocol.TOTAL_BLOCKS:
        raise protocol.T013Blocked("lock_incomplete_blocks", {"reason": "lock.json missing blocks"})

    locked_a_ids = list(lock_doc.get("locked_a_ids") or [])
    locked_b_ids = list(lock_doc.get("locked_b_ids") or [])
    if len(locked_a_ids) != protocol.LOCKED_A_COUNT or len(locked_b_ids) != protocol.LOCKED_PAIR_COUNT:
        raise protocol.T013Blocked(
            "lock_incomplete_pairs",
            {"reason": "lock.json must list 18 a and 18 b trajectories"},
        )

    trajectories_meta = lock_doc.get("trajectories") or {}
    if len(trajectories_meta) != protocol.TOTAL_TRAJECTORIES:
        raise protocol.T013Blocked(
            "lock_incomplete_matrix",
            {"reason": f"lock.json must list {protocol.TOTAL_TRAJECTORIES} trajectories"},
        )

    # 校验全部 36 条锁定轨迹的关键文件未被篡改或缺失
    for tid in locked_a_ids + locked_b_ids:
        t_meta = trajectories_meta.get(tid)
        if not t_meta:
            raise protocol.T013Blocked("lock_missing_trajectory", {"trajectory_id": tid})
        t_dir = output_dir / "trajectories" / tid
        for file_key, sha_key in (
            ("history", "history_sha256"),
            ("best_weights", "best_weights_sha256"),
            ("arrays", "arrays_sha256"),
        ):
            fpath = t_dir / protocol.TRAJECTORY_FILES[file_key]
            if not fpath.is_file():
                raise protocol.T013Blocked(
                    "locked_file_missing",
                    {"trajectory_id": tid, "file": str(fpath)},
                )
            if protocol.sha256_file(fpath) != t_meta.get(sha_key):
                raise protocol.T013Blocked(
                    "locked_file_tampered",
                    {"trajectory_id": tid, "file": str(fpath)},
                )
        # 复核 history 最早最低轮次
        hist_doc = _read_json(t_dir / protocol.TRAJECTORY_FILES["history"])
        earliest, _ = engine.earliest_best_epoch_from_history(list(hist_doc.get("epochs") or []))
        if earliest != int(t_meta["best_epoch"]):
            raise protocol.T013Blocked(
                "locked_best_epoch_mismatch",
                {"trajectory_id": tid, "lock_epoch": t_meta["best_epoch"], "history_epoch": earliest},
            )

    return lock_doc


def _load_best_checkpoint_and_predict(
    output_dir: Path,
    config: protocol.BacktestConfig,
    t_meta: Mapping[str, Any],
    eval_bundle: t013_data.FoldEvalBundle,
) -> Tuple[np.ndarray, np.ndarray, str, int]:
    """加载已锁定轨迹的 weights/best.pt 并前向推理 validation 与 eval（EvolveGCN-H 冷启动）。"""
    tid = str(t_meta["trajectory_id"])
    t_dir = output_dir / "trajectories" / tid
    t_cfg = _read_json(t_dir / protocol.TRAJECTORY_FILES["config"])
    device = str(t_cfg.get("device", config.device))
    protocol.validate_device(device)

    w_path = t_dir / protocol.TRAJECTORY_FILES["best_weights"]
    try:
        ckpt = torch.load(w_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise protocol.T013Error(f"{tid}: cannot load weights {w_path}: {exc}") from exc
    if not isinstance(ckpt, Mapping):
        raise protocol.T013Error(f"{tid}: weights payload is not a mapping")
    protocol.reject_main_split_artifact(ckpt, label=f"{tid} best_weights")
    if ckpt.get("trajectory_id") != tid:
        raise protocol.T013Error(f"{tid}: weights trajectory_id mismatch ({ckpt.get('trajectory_id')!r})")

    model_name = str(t_meta["model"])
    seed = int(t_meta["model_seed"])
    net = engine.build_model(
        model_name,
        num_nodes=eval_bundle.node_count,
        seed=seed,
        device=device,
    )
    resolved = engine.resolve_device(device)
    net.load_state_dict(
        {k: v.to(device=resolved, dtype=torch.float32) for k, v in ckpt["model_state"].items()}
    )
    scale = float(ckpt["scale"])
    if abs(scale - eval_bundle.scale) > 1e-12 * max(1.0, eval_bundle.scale):
        raise protocol.T013Error(f"{tid}: checkpoint scale {scale} != fold scale {eval_bundle.scale}")

    val_pred = engine.predict_model(
        model_name,
        net,
        eval_bundle.validation_inputs,
        scale,
        node_chunk=config.node_chunk,
        device=device,
    )
    eval_pred = engine.predict_model(
        model_name,
        net,
        eval_bundle.eval_inputs,
        scale,
        node_chunk=config.node_chunk,
        device=device,
    )
    if not (np.isfinite(val_pred).all() and np.isfinite(eval_pred).all()):
        raise protocol.T013Error(f"{tid}: inference produced non-finite values")

    # 校验 weights 重放 validation 与锁定时一致
    tol = protocol.repetition_tolerance_for_device(device)
    with np.load(t_dir / protocol.TRAJECTORY_FILES["arrays"], allow_pickle=False) as loaded:
        saved_val_pred = np.asarray(loaded["validation_prediction"], dtype=np.float64)
    val_replay_diff = float(np.max(np.abs(val_pred - saved_val_pred))) if val_pred.size else 0.0
    if val_replay_diff > max(tol, 1e-6 * max(1.0, float(np.max(np.abs(saved_val_pred))))):
        raise protocol.T013Error(
            f"{tid}: replayed validation prediction differs from saved arrays by {val_replay_diff}"
        )
    param_count = int(ckpt.get("parameter_count", engine.trainable_parameter_count(net)))
    return val_pred, eval_pred, device, param_count


def _format_summary_markdown(report_doc: Mapping[str, Any]) -> str:
    lines: List[str] = [
        "# P02-T013 r0 两折开发时间回测报告",
        "",
        f"- 科学版本: `{report_doc['scientific_version']}`",
        f"- 证据角色: `{report_doc['evidence_role']}`（`eval` 仅作开发时间回测，不替代主测试期 `2023-07..12`）",
        f"- 主参照基线: `{report_doc['primary_reference']}`",
        f"- 锁定清单摘要: `{report_doc['lock_sha256']}`",
        "",
        "## 1. 跨 seed 汇总（各折 × 模型 `a` 轨迹，seeds 0, 1, 2）",
        "",
        "| 折 | 模型 | 选中学习率 | Eval Mean MAE | Eval Median MAE | Eval Std MAE | Eval Range MAE | Worst Seed (Eval MAE) | Mean Gain vs LastValue |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    cross_seed = report_doc["cross_seed_summaries"]
    for block in matrix.all_blocks():
        s = cross_seed[block.block_id]
        ev = s["eval"]
        worst = s["worst_seed_eval"]
        gain_mean = ev["MAE_gain_vs_LastValue"]["mean"]
        gain_str = f"{gain_mean * 100:+.2f}%" if gain_mean is not None else "N/A"
        lines.append(
            f"| {block.fold} | {block.model} | {s['selected_learning_rate']:g} | "
            f"{ev['MAE']['mean']:.4f} | {ev['MAE']['median']:.4f} | {ev['MAE']['std']:.4f} | "
            f"{ev['MAE']['range']:.4f} | seed {worst['model_seed']} ({worst['eval_MAE']:.4f}) | {gain_str} |"
        )

    lines.extend(
        [
            "",
            "## 2. 跨期稳健性判定（两折跨 seed 平均 eval MAE 收益均正）",
            "",
            "| 模型 | Fold A Mean Gain | Fold B Mean Gain | 两折均正 | Fold A RMSE 变化 | Fold B RMSE 变化 | RMSE 恶化均 ≤1% |",
            "| --- | ---: | ---: | --- | ---: | ---: | --- |",
        ]
    )
    for model_name in protocol.MODELS:
        j = report_doc["cross_period_judgments"][model_name]
        ga = j["fold_A_mean_eval_MAE_gain_vs_LastValue"]
        gb = j["fold_B_mean_eval_MAE_gain_vs_LastValue"]
        ra = j["fold_A_mean_eval_RMSE_change_vs_LastValue"]
        rb = j["fold_B_mean_eval_RMSE_change_vs_LastValue"]
        lines.append(
            f"| {model_name} | {ga * 100:+.2f}% | {gb * 100:+.2f}% | "
            f"{'是' if j['both_folds_positive_eval_MAE_gain'] else '否'} | "
            f"{ra * 100:+.2f}% | {rb * 100:+.2f}% | "
            f"{'是' if j['both_folds_rmse_degradation_within_1pct'] else '否'} |"
        )

    lines.extend(
        [
            "",
            "## 3. 模型间排名变化（Validation -> Eval，跨 seed 平均 MAE）",
            "",
        ]
    )
    for fold in protocol.FOLDS:
        bm = report_doc["rank_shifts"]["between_models"][fold]
        lines.append(
            f"- Fold {fold}: validation={bm['validation_mean_order']} -> eval={bm['eval_mean_order']}"
        )
    lines.append("")
    return "\n".join(lines)


def run_report(
    config: protocol.BacktestConfig,
    *,
    argv: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """核验 lock.json 后解锁 eval，生成全 seed 评估报告、基线对齐与完整持久化交付产物。"""
    started = time.perf_counter()
    with ledger.single_worker(config, "report"):
        ledger.append_command_log(config.output_dir, "report", argv)
        batch_ledger = ledger.SessionLedger.load_or_create(config, require_existing=True)

        # 1. 硬性验证 lock.json（未锁定或篡改时在解码任何 eval 列前直接拒绝）
        lock_doc = verify_lock_for_report(config)
        lock_sha = str(lock_doc["lock_sha256"])

        demand_path = config.resolve_demand_path()
        t013_data.EVAL_ACCESS.arm("report", lock_sha)
        try:
            eval_bundles = {
                fold: t013_data.load_fold_eval_bundle(
                    fold, demand_path=demand_path, stage="report"
                )
                for fold in protocol.FOLDS
            }
        finally:
            t013_data.EVAL_ACCESS.disarm()

        # 2. 折内基线生成 + P01-T007 硬性对齐检验
        fold_baselines: Dict[str, Dict[str, Any]] = {}
        fold_baseline_scores: Dict[str, Dict[str, Dict[str, Any]]] = {}
        baseline_preds_by_fold_split: Dict[Tuple[str, str], Dict[str, np.ndarray]] = {}
        targets_val: Dict[str, np.ndarray] = {}
        targets_eval: Dict[str, np.ndarray] = {}

        for fold, bundle in eval_bundles.items():
            base_res = baselines.compute_fold_eval_baselines(
                bundle, verify_p01_reference=bool(config.p01_reference_check)
            )
            fold_baselines[fold] = base_res
            targets_val[fold] = np.asarray(bundle.validation_targets, dtype=np.float64)
            targets_eval[fold] = np.asarray(bundle.eval_targets, dtype=np.float64)
            act_masks = bundle.masks_info["activity_group_masks"]
            const_masks = bundle.masks_info["constant_group_masks"]

            fold_baseline_scores[fold] = {"validation": {}, protocol.EVAL_SPLIT_NAME: {}}
            for split_name, gold_arr, pred_map in (
                ("validation", targets_val[fold], base_res["validation_predictions"]),
                (protocol.EVAL_SPLIT_NAME, targets_eval[fold], base_res["eval_predictions"]),
            ):
                baseline_preds_by_fold_split[(fold, split_name)] = pred_map
                for b_name, b_arr in pred_map.items():
                    fold_baseline_scores[fold][split_name][b_name] = (
                        checks.compute_split_prediction_metrics(
                            b_arr,
                            gold_arr,
                            fold=fold,
                            split_name=split_name,
                            activity_masks=act_masks,
                            constant_masks=const_masks,
                        )
                    )

        # 3. 加载全部 36 条锁定 a/b 轨迹权重并在 validation & eval 上推理
        selections = lock_doc["selections"]
        pairs_spec = matrix.resolved_a_and_b_pairs(selections)
        locked_a_ids = [p["trajectory_a"] for p in pairs_spec]
        locked_b_ids = [p["trajectory_b"] for p in pairs_spec]
        trajectories_meta = lock_doc["trajectories"]

        preds_a_b: Dict[str, Dict[str, np.ndarray]] = {}
        device_by_id: Dict[str, str] = {}
        traj_records: Dict[str, Dict[str, Any]] = {}
        a_records: Dict[str, Dict[str, Any]] = {}

        for tid in locked_a_ids + locked_b_ids:
            t_meta = trajectories_meta[tid]
            fold = str(t_meta["fold"])
            bundle = eval_bundles[fold]
            val_pred, eval_pred, t_dev, param_count = _load_best_checkpoint_and_predict(
                config.output_dir, config, t_meta, bundle
            )
            preds_a_b[tid] = {"validation": val_pred, protocol.EVAL_SPLIT_NAME: eval_pred}
            device_by_id[tid] = t_dev

            act_masks = bundle.masks_info["activity_group_masks"]
            const_masks = bundle.masks_info["constant_group_masks"]
            val_m = checks.compute_split_prediction_metrics(
                val_pred,
                targets_val[fold],
                fold=fold,
                split_name="validation",
                activity_masks=act_masks,
                constant_masks=const_masks,
                baseline_preds=baseline_preds_by_fold_split[(fold, "validation")],
            )
            eval_m = checks.compute_split_prediction_metrics(
                eval_pred,
                targets_eval[fold],
                fold=fold,
                split_name=protocol.EVAL_SPLIT_NAME,
                activity_masks=act_masks,
                constant_masks=const_masks,
                baseline_preds=baseline_preds_by_fold_split[(fold, protocol.EVAL_SPLIT_NAME)],
            )
            t_rec = {
                "trajectory_id": tid,
                "fold": fold,
                "model": str(t_meta["model"]),
                "model_seed": int(t_meta["model_seed"]),
                "repeat_role": "a" if tid in locked_a_ids else "b",
                "learning_rate": float(t_meta["learning_rate"]),
                "best_epoch": int(t_meta["best_epoch"]),
                "parameter_count": int(param_count),
                "device": t_dev,
                "splits": {
                    "validation": val_m,
                    protocol.EVAL_SPLIT_NAME: eval_m,
                },
            }
            traj_records[tid] = t_rec
            if tid in locked_a_ids:
                a_records[tid] = t_rec

        # 4. 重复性复核（validation 与 eval 全部 18 对）、跨 seed 汇总、排名变化与跨期判定
        val_rep = checks.compute_pair_repetition_metrics(
            pairs_spec, preds_a_b, targets_val, device_by_id, split_name="validation"
        )
        eval_rep = checks.compute_pair_repetition_metrics(
            pairs_spec, preds_a_b, targets_eval, device_by_id, split_name=protocol.EVAL_SPLIT_NAME
        )
        cross_seed = checks.compute_cross_seed_summaries(a_records, selections)
        rank_shifts = checks.compute_rank_shifts(cross_seed, fold_baseline_scores)
        cross_period = checks.compute_cross_period_judgments(cross_seed)

        folds_payload: Dict[str, Any] = {}
        for fold in protocol.FOLDS:
            bundle = eval_bundles[fold]
            base_res = fold_baselines[fold]
            folds_payload[fold] = {
                "fold": fold,
                "scope": bundle.definition.scope_label,
                "fitting_observation_months": list(bundle.definition.fitting_observation_months),
                "validation_starts": list(bundle.definition.validation_starts),
                "eval_starts": list(bundle.definition.evaluation_starts),
                "eval_target_months": list(bundle.definition.eval_target_months),
                "rms": bundle.rms_info,
                "activity_counts": bundle.masks_info["activity_counts"],
                "constant_count": bundle.masks_info["constant_count"],
                "nonconstant_count": bundle.masks_info["nonconstant_count"],
                "identity": bundle.identity_payload(),
                "p01_t007_alignment": base_res["p01_t007_alignment"],
                "shared_ridge_selected_lambda": base_res["shared_ridge_selected_lambda"],
                "p01_t007_naive_ref": base_res["p01_t007_naive_ref"],
                "baselines": fold_baseline_scores[fold],
            }

        # 5. 保存 report/arrays.npz 供纯 NumPy 脱机复算
        npz_dict: Dict[str, np.ndarray] = {}
        for fold in protocol.FOLDS:
            bundle = eval_bundles[fold]
            npz_dict[f"fold_{fold}__validation_targets"] = targets_val[fold]
            npz_dict[f"fold_{fold}__eval_targets"] = targets_eval[fold]
            npz_dict[f"fold_{fold}__node_keys"] = np.ascontiguousarray(bundle.node_keys, dtype=np.int64)
            for m_key, m_arr in bundle.masks_info["masks"].items():
                npz_dict[f"fold_{fold}__mask__{m_key}"] = np.asarray(m_arr)
            for split_name in ("validation", protocol.EVAL_SPLIT_NAME):
                for b_name, b_arr in baseline_preds_by_fold_split[(fold, split_name)].items():
                    npz_dict[f"fold_{fold}__baseline__{split_name}__{b_name}"] = np.ascontiguousarray(
                        b_arr, dtype=np.float64
                    )
        for tid in locked_a_ids + locked_b_ids:
            skey = checks.safe_array_key(tid)
            npz_dict[f"traj__{skey}__validation"] = np.ascontiguousarray(
                preds_a_b[tid]["validation"], dtype=np.float64
            )
            npz_dict[f"traj__{skey}__eval"] = np.ascontiguousarray(
                preds_a_b[tid][protocol.EVAL_SPLIT_NAME], dtype=np.float64
            )

        report_dir = config.output_dir / "report"
        report_dir.mkdir(parents=True, exist_ok=True)
        arr_buf = io.BytesIO()
        np.savez(arr_buf, **npz_dict)
        protocol.write_bytes_atomic(
            config.output_dir / protocol.DELIVERY_FILES["report_arrays"], arr_buf.getvalue()
        )

        report_body: Dict[str, Any] = {
            "report_version": protocol.REPORT_VERSION,
            "report_protocol": protocol.REPORT_PROTOCOL,
            "scientific_version": protocol.SCIENTIFIC_VERSION,
            "evidence_role": protocol.EVIDENCE_ROLE,
            "eval_split_name": protocol.EVAL_SPLIT_NAME,
            "primary_reference": "LastValue",
            "purpose": config.purpose,
            "device": config.device,
            "lock_sha256": lock_sha,
            "protocol_identity_sha256": lock_doc["protocol_identity_sha256"],
            "learning_diagnostics": lock_doc["learning_diagnostics"],
            "folds": folds_payload,
            "trajectories": traj_records,
            "repetition_checks": {
                "validation": val_rep,
                protocol.EVAL_SPLIT_NAME: eval_rep,
            },
            "cross_seed_summaries": cross_seed,
            "rank_shifts": rank_shifts,
            "cross_period_judgments": cross_period,
            "main_split_historical_comparison": dict(protocol.MAIN_SPLIT_HISTORICAL_REFERENCE),
            "main_test_months_2023_07_to_12_decoded": False,
        }
        # 确保 report 中绝对没有 'test' split
        test_hits = checks._assert_no_test_split_keys(report_body)
        if test_hits:
            raise protocol.T013Error(f"internal error: forbidden 'test' key generated: {test_hits}")

        report_sha = protocol.content_sha256(report_body)
        report_doc = {**report_body, "report_sha256": report_sha, "generated_at": protocol.utc_now()}
        protocol.write_json_atomic(
            config.output_dir / protocol.DELIVERY_FILES["report"], report_doc
        )

        summary_md = _format_summary_markdown(report_doc)
        protocol.write_text_atomic(
            config.output_dir / protocol.DELIVERY_FILES["report_summary"], summary_md
        )

        elapsed = max(0.0, time.perf_counter() - started)
        batch_ledger.record(
            execution_id=f"report:{report_sha[:12]}",
            stage="report",
            status="completed",
            seconds=elapsed,
            device=config.device,
            note="two-fold eval report generated",
        )

        provenance_doc = {
            "scientific_version": protocol.SCIENTIFIC_VERSION,
            "evidence_role": protocol.EVIDENCE_ROLE,
            "eval_split_name": protocol.EVAL_SPLIT_NAME,
            "main_test_months_decoded": False,
            "lock_sha256": lock_sha,
            "report_sha256": report_sha,
            "protocol_identity": protocol.protocol_identity_payload(),
            "ledger_summary": batch_ledger.summary(),
            "generated_at": protocol.utc_now(),
        }
        protocol.write_json_atomic(
            config.output_dir / protocol.DELIVERY_FILES["report_provenance"], provenance_doc
        )

        # 写入报告交付清单 artifacts-sha256.json 供脱机 recompute 验证
        covered_paths: List[str] = [
            protocol.DELIVERY_FILES["config"],
            protocol.DELIVERY_FILES["plan"],
            protocol.DELIVERY_FILES["preflight"],
            protocol.DELIVERY_FILES["cost_sample"],
            protocol.DELIVERY_FILES["pair_gate"],
            protocol.DELIVERY_FILES["selection"],
            protocol.DELIVERY_FILES["lock"],
            protocol.DELIVERY_FILES["report"],
            protocol.DELIVERY_FILES["report_arrays"],
            protocol.DELIVERY_FILES["report_provenance"],
            protocol.DELIVERY_FILES["report_summary"],
        ]
        for tid in locked_a_ids + locked_b_ids:
            for fk in ("history", "best_weights", "arrays"):
                covered_paths.append(f"trajectories/{tid}/{protocol.TRAJECTORY_FILES[fk]}")

        manifest_files = {}
        for rel in covered_paths:
            fpath = config.output_dir / rel
            manifest_files[rel] = {
                "sha256": protocol.sha256_file(fpath),
                "bytes": int(fpath.stat().st_size),
            }
        manifest_doc = {
            "scientific_version": protocol.SCIENTIFIC_VERSION,
            "algorithm": "sha256",
            "generated_at": protocol.utc_now(),
            "files": manifest_files,
        }
        protocol.write_json_atomic(
            config.output_dir / protocol.DELIVERY_FILES["report_manifest"], manifest_doc
        )

        return {
            "scientific_version": protocol.SCIENTIFIC_VERSION,
            "evidence_role": protocol.EVIDENCE_ROLE,
            "stage": "report",
            "lock_sha256": lock_sha,
            "report_sha256": report_sha,
            "eval_repetition_status": eval_rep["status"],
            "cross_period_positive_models": [
                m for m, j in cross_period.items() if j["supports_cross_period_positive_evidence"]
            ],
            "report_path": str(config.output_dir / protocol.DELIVERY_FILES["report"]),
            "elapsed_seconds": elapsed,
        }
