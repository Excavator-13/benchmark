"""Chapter 1-3 input preflight: data, historical controls and frozen graph.

This is deliberately not a training stage.  It decodes only fit-scope demand
months, validates the complete T007 history without testing, verifies the
frozen T009 graph and prepares the reusable skill-level control/index caches.
Formal model/operator probes are added by the later environment stage.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import numpy as np

from . import artifacts
from . import data as t010_data
from . import graph as t010_graph
from . import historical as t010_history
from . import protocol

__all__ = ["run_input_preflight"]


def _sha256_json(payload: Mapping[str, Any]) -> str:
    return protocol.content_sha256(payload)


def run_input_preflight(
    run: artifacts.RunDirectory,
    *,
    data_path: Optional[Path] = None,
    t009_dir: Optional[Path] = None,
    t007_run: Optional[Path] = None,
    read_checkpoints: bool = True,
    build_graph_cache: bool = True,
    historical_expected: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Verify all chapter 1-3 inputs and persist a structured comparison table.

    A historical mismatch raises :class:`historical.HistoricalError` before the
    caller writes a passing preflight; the receipt carries its archive-index
    recovery pointer.  No report array or test month is decoded by this path.
    """
    fit = t010_data.load_fit_arrays(stage="preflight", demand_path=data_path)
    rms = t010_data.training_rms(fit.arrays.preprocessing_values)
    masks = t010_data.training_masks(fit.arrays.preprocessing_values)
    mask_receipt = {
        name: {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "sha256": t010_graph.t009_array_sha256(np.asarray(value)),
        }
        for name, value in sorted(masks.items())
    }
    try:
        historical_audit = t010_history.validate_historical_run(
            t007_run,
            read_checkpoints=read_checkpoints,
            **dict(historical_expected or {}),
        )
        historical_audit = t010_history.compare_historical_to_t010(
            historical_audit,
            fit_identity=fit.identity,
            training_rms=rms,
            masks=masks,
        )
    except t010_history.HistoricalError as exc:
        artifacts.atomic_write_json(
            run.paths.pause_json,
            {
                **exc.receipt,
                "run_id": run.run_id,
                "purpose": run.purpose,
                "created_at": artifacts.now(),
            },
        )
        raise
    graph_identity_path = run.paths.inputs_dir / "graph-identity.json"
    historical_path = run.paths.inputs_dir / "historical-preflight.json"
    data_identity_path = run.paths.inputs_dir / "data-identity.json"
    artifacts.atomic_write_json(data_identity_path, fit.identity)
    artifacts.atomic_write_json(historical_path, historical_audit.as_dict())

    frozen = t010_graph.load_frozen_graph(
        t009_dir, formal=(run.purpose == "formal")
    )
    artifacts.atomic_write_json(
        graph_identity_path,
        {
            "kind": "t010-frozen-graph-input-identity",
            "identity": frozen.identity,
            "identity_id": frozen.identity_id(),
        },
    )
    cache_summary: Dict[str, Any] = {
        "status": "skipped",
        "reason": "build_graph_cache=False",
    }
    if build_graph_cache:
        cache_summary = t010_graph.prepare_graph_cache(frozen, run.paths.graph_dir)
        cache_summary["status"] = "pass"

    payload: Dict[str, Any] = {
        "kind": "t010-preflight",
        "artifact_format_version": protocol.ARTIFACT_FORMAT_VERSION,
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "task_id": protocol.TASK_ID,
        "run_id": run.run_id,
        "purpose": run.purpose,
        "created_at": artifacts.now(),
        "protocol_id": protocol.protocol_content_sha256(),
        "source_inventory_id": run.identity.get("source", {}).get("inventory_id"),
        "status": "pass",
        "checks": {
            "config": {
                "matrix": protocol.condition_counts(),
                "samples": [condition.slug() for condition in protocol.sample_conditions()],
                "formal_config": protocol.FormalConfig().as_dict() if run.purpose == "formal" else None,
                "formal_scope_verified": True,
                "fixture_isolated": run.purpose == "fixture",
            },
            "data": {
                "identity": fit.identity,
                "training_rms": rms,
                "activity_masks": mask_receipt,
                "train_windows": int(fit.arrays.train_inputs.shape[0]),
                "validation_windows": int(fit.arrays.validation_inputs.shape[0]),
                "input_length": protocol.INPUT_LENGTH,
                "horizon": protocol.HORIZON,
                "test_month_count_decoded": 0,
                "fit_arrays_asserted_no_test_labels": True,
                "stage": "preflight",
            },
            "historical": {
                "status": "pass",
                "run_id": historical_audit.run_id,
                "records_a": len(historical_audit.records.get("a", [])),
                "records_b": len(historical_audit.records.get("b", [])),
                "selected_alpha": historical_audit.selection["selected_alpha"],
                "sensitivity_alpha": historical_audit.selection["sensitivity_alpha"],
                "comparison_count": len(historical_audit.comparisons),
                "manifest_warnings": historical_audit.manifest_warnings,
                "checkpoint_history_audited": bool(
                    read_checkpoints and historical_audit.checkpoint_audits
                ),
                "test_arrays_decoded": False,
                "evidence_file": "inputs/historical-preflight.json",
            },
            "graph": {
                "identity": frozen.identity,
                "identity_id": frozen.identity_id(),
                "coverage_nodes": int(frozen.skill_coverage().sum()),
                "skills": frozen.source.node_count,
                "undirected_edges": frozen.source.edge_count,
                "source_file": "inputs/graph-identity.json",
            },
            "graph_cache": {
                "status": cache_summary.get("status"),
                "indexes": cache_summary.get("indexes"),
                "three_controls_generated_once": cache_summary.get(
                    "three_controls_generated_once"
                ),
                "control_audit_id": (cache_summary.get("control_audit") or {}).get(
                    "audit_id"
                ),
            },
        },
        "test_arrays_decoded": False,
        "historical_test_arrays_decoded": False,
        "statistics_or_scores_decoded": False,
        "next_stage_requires": "formal model/environment probes and admission-specific work are not part of this preflight",
    }
    payload["preflight_id"] = _sha256_json(
        {key: value for key, value in payload.items() if key != "preflight_id"}
    )
    artifacts.atomic_write_json(run.paths.preflight_json, payload)
    return payload
