"""Synthetic fixtures for staged experiment configurations.

Everything here is synthetic: temporary configuration files, in-memory demand
arrays, temporary protocol documents and temporary ledgers.  No real research
data, protocol evidence or namespace is read or written.
"""

from __future__ import annotations

import json
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence
from unittest.mock import patch

import numpy as np

from benchmark.nograph_baseline import protocol as p01
from benchmark.multivariate_time_series.temporal import plan as temporal_plan
from benchmark.multivariate_time_series.temporal import protocol, resources, selection as temporal_selection

REGION_VERSION = protocol.REGION_SCIENTIFIC_VERSION
SYNTHETIC_VERSION = "P2-effective-training-L6-H3-synthetic-acceptance"


@contextmanager
def formal_region_policy(root, *, history_seconds=1.0):
    plan = temporal_plan.frozen_region_plan()
    names = plan.protocol_documents
    paths = [root / f"ancestor-{index}.md" for index in range(len(names))]
    for index, path in enumerate(paths):
        path.write_text(f"# Frozen synthetic document {index}\n", encoding="utf-8")
    documents = tuple(zip(names, paths))
    binding = root / "protocol-v4-region.binding.json"
    ledger = resources.Ledger(root / "original-ledger.json", batch_id=resources.T006_BATCH_ID)
    ledger.record(execution_id="history", run_id="history", seconds=history_seconds)
    with ExitStack() as mocks:
        resolve = protocol.resolve_document
        for name, value in {
            "P02_REGION_PROTOCOL_PATH": paths[0],
            "P02_REGION_BINDING_PATH": binding,
            "P02_REGION_PROTOCOL_DOCUMENTS": documents,
            "P02_PROTOCOL_DOCUMENTS": documents[1:],
            "P02_V2_PROTOCOL_SHA256": protocol.protocol_document_sha256(paths[2]),
            "P02_INHERITED_PROTOCOL_SHA256": protocol.protocol_document_sha256(paths[3]),
            "resolve_document": lambda name, **kwargs: dict(documents).get(name) or resolve(name, **kwargs),
        }.items():
            mocks.enter_context(patch.object(protocol, name, value))
        mocks.enter_context(patch.object(resources, "T006_LEDGER_PATH", ledger.path))
        mocks.enter_context(patch.object(resources, "T006_LEDGER_ID", ledger.payload["ledger_id"]))
        _write(binding, {
            "version": 1, "plan_sha256": plan.sha256, "protocol_identity": plan.protocol_identity(),
        })
        yield plan, ledger, binding, paths

SMALL_TIERS: List[Dict[str, Any]] = [
    {
        "id": "20",
        "epochs": 20,
        "diagnostic_epochs": [10, 20],
        "tail_start_epoch": 16,
        "tail_end_epoch": 20,
    },
    {
        "id": "30",
        "epochs": 30,
        "diagnostic_epochs": [10, 20, 30],
        "tail_start_epoch": 24,
        "tail_end_epoch": 30,
    },
]


def plan_payload(
    *,
    dataset: str = "region",
    mode: str = "count",
    model: str = "GRU",
    scientific_version: str = REGION_VERSION,
    tiers: Optional[Sequence[Mapping[str, Any]]] = None,
    protocol_documents: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "schema_version": 1,
        "scientific_version": scientific_version,
        "dataset": dataset,
        "mode": mode,
        "model": model,
        "tiers": [dict(tier) for tier in (tiers or SMALL_TIERS)],
    }
    if protocol_documents is not None:
        payload["protocol_documents"] = list(protocol_documents)
    return payload


def make_plan(**kwargs: Any) -> temporal_plan.ExperimentPlan:
    return temporal_plan.ExperimentPlan.from_payload(plan_payload(**kwargs))


def write_plan(path: Path, payload: Optional[Mapping[str, Any]] = None, **kwargs: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    document = dict(payload) if payload is not None else plan_payload(**kwargs)
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return path


def write_protocol_documents(directory: Path, *, version: str = SYNTHETIC_VERSION) -> List[str]:
    """Write two temporary ordered protocol documents and return their paths."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths: List[str] = []
    for name, text in (
        ("synthetic-acceptance.md", f"# synthetic acceptance protocol\n\nversion {version}\n"),
        ("synthetic-inherited.md", "# inherited synthetic protocol\n"),
    ):
        path = directory / name
        path.write_text(text, encoding="utf-8")
        paths.append(str(path))
    return paths


def compatible_ridge(*, dataset: str = "region", data_sha: str = "a" * 64,
                     keys_sha: str = "b" * 64) -> Dict[str, Any]:
    split = protocol.split_payload()
    return {
        "dataset": dataset,
        "data_sha256": data_sha,
        "node_keys_sha256": keys_sha,
        "split": {
            "validation_starts": list(split["validation_starts"]),
            "validation_target_months": list(split["validation_target_months"]),
        },
        "selection": {
            "lambda": 0.01,
            "selected_on": "validation",
            "metric": "validation original-unit MSE",
            "tie_break": "larger lambda",
        },
        "preprocessing": {
            "definition": "per-node standardization",
            "ddof": 0,
            "constant_node_std": 1,
            "training_months": list(protocol.train_observation_months()),
        },
        "validation": {"MAE": 6.0, "MSE": 36.0},
    }


def _history(
    epochs: int, values: Optional[Sequence[float]] = None
) -> List[Dict[str, Any]]:
    if values is None:
        values = [max(100.0 - index, 1.0) for index in range(epochs)]
    records = []
    for index, value in enumerate(values):
        records.append(
            {
                "epoch": index + 1,
                "updates": (index + 1) * protocol.UPDATES_PER_EPOCH,
                "validation_MSE": float(value),
                "validation_MAE": float(np.sqrt(max(float(value), 0.0))),
                "online_train_loss_mixed_parameters": float(value) / 2.0,
                "clipped_updates": 1,
                "pre_clip_norm_max": 1.5,
                "wall_seconds": 1.0,
            }
        )
    return records


def synthetic_plan_run(
    root: Path,
    run_id: str,
    plan: temporal_plan.ExperimentPlan,
    tier_id: str,
    *,
    seed: int = 0,
    learning_rate: float = 1e-3,
    repeat_role: str = "a",
    candidate_role: str = "confirmation",
    state: str = "completed",
    history_values: Optional[Sequence[float]] = None,
    init_train: float = 10.0,
    init_validation: float = 20.0,
    best_train: float = 8.0,
    best_validation: float = 18.0,
    validation_mae: float = 9.0,
    zero_mae: float = 10.0,
    reproduction_status: str = "pass",
    controls_complete: bool = True,
    data_sha: str = "a" * 64,
    keys_sha: str = "b" * 64,
    environment: Optional[Mapping[str, Any]] = None,
    node_count: int = 4,
    purpose: str = "development",
    write_snapshot: bool = True,
    snapshot_override: Optional[Mapping[str, Any]] = None,
    budget: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Write a plan-bound synthetic run with controlled saved evidence."""
    directory = Path(root) / run_id
    suffix = 2
    while directory.exists():
        directory = Path(root) / f"{run_id}-{suffix}"
        suffix += 1
    directory.mkdir(parents=True, exist_ok=False)
    tier = plan.tier(tier_id)
    records = _history(tier.epochs, history_values)
    config = protocol.FitConfig(
        model=plan.model,
        seed=seed,
        learning_rate=learning_rate,
        epochs=tier.epochs,
        hidden_size=32,
        layers=1,
        node_chunk=3,
        grad_clip=1.0,
        threads=1,
        diagnostic_epochs=tier.diagnostic_epochs,
    )
    plan_block = temporal_plan.plan_block(plan, tier)
    condition = protocol.condition_identity(
        config,
        dataset=plan.dataset,
        mode=plan.mode,
        data_sha256=data_sha,
        keys_sha256=keys_sha,
        protocol_sha256=plan.protocol_sha256(),
        **temporal_plan.condition_tier_fields(plan, tier),
    )
    config_doc = {
        "artifact_format_version": protocol.ARTIFACT_FORMAT_VERSION,
        "scientific_version": plan.scientific_version,
        "run_id": run_id,
        "operation": "fit",
        "purpose": purpose,
        "dataset": {
            "name": plan.dataset,
            "mode": plan.mode,
            "key_columns": list(p01.node_key_columns(plan.dataset)),
            "nodes": node_count,
        },
        "config": config.to_payload(),
        "protocol_controls": {
            "complete": bool(controls_complete),
            "deviations": [] if controls_complete else ["synthetic deviation"],
        },
        "roles": {"candidate_role": candidate_role, "repeat_role": repeat_role},
        "condition": condition,
        "split": protocol.split_payload(),
        "parent": None,
        "plan": plan_block,
    }
    if budget is not None:
        config_doc["budget"] = dict(budget)
    scores: Dict[str, Any] = {
        "init": {
            "train": {"MSE": float(init_train), "MAE": float(np.sqrt(init_train))},
            "validation": {
                "MSE": float(init_validation),
                "MAE": float(np.sqrt(init_validation)),
            },
            "updates": 0,
            "epoch": 0,
        },
        "best": {
            "train": {"MSE": float(best_train), "MAE": float(np.sqrt(best_train))},
            "validation": {
                "MSE": float(best_validation),
                "MAE": float(np.sqrt(best_validation)),
            },
            "updates": protocol.UPDATES_PER_EPOCH,
            "epoch": 1,
            "reproduction": {
                "status": reproduction_status,
                "saved": {"MSE": float(best_validation), "MAE": validation_mae},
                "reevaluated": {"MSE": float(best_validation), "MAE": validation_mae},
                "absolute_differences": {"MSE": 0.0, "MAE": 0.0},
                "tolerance": 1e-6,
            },
        },
    }
    for epoch in tier.diagnostic_epochs:
        if epoch <= len(records):
            scores[str(epoch)] = {
                "epoch": int(epoch),
                "updates": int(epoch) * protocol.UPDATES_PER_EPOCH,
                "train": dict(scores["best"]["train"]),
                "validation": dict(scores["best"]["validation"]),
            }
    default_environment = environment or {
        "python_version_info": [3, 11, 17],
        "platform": "fixture-platform",
        "machine": "fixture-machine",
        "device": "cpu",
        "threads": 1,
        "packages": {"torch": "fixture-torch"},
        "thread_environment": {},
        "determinism": {"num_threads": 1},
    }
    provenance = {
        "source": {"files": {"fixture.py": {"sha256": "fixture-source"}}},
        "environment": dict(default_environment),
        "artifact_format_version": protocol.ARTIFACT_FORMAT_VERSION,
        "scientific_version": plan.scientific_version,
        "data": {
            "dataset": plan.dataset,
            "mode": plan.mode,
            "source_sha256": data_sha,
            "node_keys_sha256": keys_sha,
            "nodes": node_count,
        },
        "protocol": {
            "sha256": plan.protocol_sha256(),
            "version": plan.scientific_version,
            "identity": plan.protocol_identity(),
        },
        "plan": plan_block,
    }
    baselines = {
        "scores": {
            "Zero": {"MAE": float(zero_mae), "MSE": float(zero_mae) ** 2},
            "LastValue": {"MAE": 5.0, "MSE": 25.0},
            "WindowMean6": {"MAE": 4.0, "MSE": 16.0},
            "TrainMean27": {"MAE": 3.0, "MSE": 9.0},
            "SeasonalNaive12": {"MAE": 6.0, "MSE": 36.0},
        },
        "identity": {"dataset": plan.dataset, "source_sha256": data_sha},
    }
    prediction = np.full((1, node_count, p01.HORIZON), float(validation_mae))
    gold = np.zeros_like(prediction)
    diagnostics = {
        "stage": "fit",
        "quantiles": {"validation_scaled_inputs": {"p50": 1.0}},
        "saturation": {"validation_fraction": 0.0},
        "prediction_scale": {"validation": {"mean": float(validation_mae)}},
        "input_zeroing": {"MAE_change": 0.1},
    }
    _write(directory / "config.json", config_doc)
    _write(directory / "provenance.json", provenance)
    _write(directory / "status.json", {"run_id": run_id, "state": state,
                                       "updated": "2026-01-01T00:00:00+08:00"})
    _write(directory / "history.json", {"epochs": records})
    _write(directory / "scores.json", scores)
    _write(directory / "validation" / "metrics.json", {
        "best": {"MSE": float(best_validation), "MAE": validation_mae,
                 "epoch": 1, "updates": protocol.UPDATES_PER_EPOCH},
        "reevaluated": {"MSE": float(best_validation), "MAE": validation_mae},
        "reproduction": scores["best"]["reproduction"],
        "history_epochs": len(records),
    })
    np.save(directory / "validation" / "prediction.npy", prediction)
    np.save(directory / "validation" / "gold.npy", gold)
    _write(directory / "baselines.json", baselines)
    _write(directory / "fit-diagnostics.json", diagnostics)
    _write(directory / "cost.json", {
        "status": "ok",
        "epochs": tier.epochs,
        "setup_seconds": 10.0,
        "steady_state_median_seconds": 1.0,
        "sample_measured_seconds": 10.0,
        "estimate_seconds": 1.3 * (10.0 + 2.0 * tier.epochs * 1.0),
        "measured": {"epoch_median_seconds": 1.0},
        "estimated": {"fit_seconds": 1.3 * (10.0 + 2.0 * tier.epochs * 1.0)},
    })
    if write_snapshot:
        document = temporal_plan.snapshot_document(plan, tier)
        if snapshot_override:
            document.update(dict(snapshot_override))
        _write(directory / temporal_plan.PLAN_FILE_NAME, document)
    return directory


def build_selection(
    block: Path,
    candidates: Sequence[Path],
    plan: temporal_plan.ExperimentPlan,
    tier_id: str,
    *,
    purpose: str = "development",
) -> Dict[str, Any]:
    """Freeze a selection from two plan-bound screening candidates."""
    tier = plan.tier(tier_id)
    loaded = [
        temporal_selection.load_candidate(
            Path(path), resolved_plan=plan, tier_id=tier.id
        )
        for path in candidates
    ]
    payload = temporal_selection.build_selection(
        loaded,
        block_id=Path(block).name,
        purpose=purpose,
        model=plan.model,
        dataset=plan.dataset,
        mode=plan.mode,
        plan=plan,
        tier=tier,
    )
    block = Path(block)
    block.mkdir(parents=True, exist_ok=True)
    _write(block / "selection.json", payload)
    _write(block / temporal_plan.PLAN_FILE_NAME,
           temporal_plan.snapshot_document(plan, tier))
    return payload


def _write(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
    return path
