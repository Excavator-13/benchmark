"""Small T010 fixtures: data, T009 cosine-shaped artifacts and T007-shaped runs.

All values here are synthetic.  Fixture builders write only under the caller's
temporary directory and never launch training or use a formal destination.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tarfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from benchmark.multivariate_time_series.shared_graph_comparison import artifacts
from benchmark.multivariate_time_series.shared_graph_comparison import data as t010_data
from benchmark.multivariate_time_series.shared_graph_comparison import graph as t010_graph
from benchmark.multivariate_time_series.shared_graph_comparison import historical as t010_history
from benchmark.multivariate_time_series.shared_graph_comparison import protocol
from benchmark.nograph_baseline import metrics as p01_metrics
from benchmark.nograph_baseline import protocol as p01

# Non-dense skill ids with two isolates.  The sparse 18-node/26-edge graph
# reaches the exact 10E-success target for each of the three frozen seeds.
FIXTURE_SKILLS: Tuple[int, ...] = (
    3, 7, 11, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 79, 101,
)
FIXTURE_CONTEXTS: Tuple[int, ...] = (0, 5)
FIXTURE_EDGES: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 6), (1, 7), (1, 8), (1, 9), (1, 15), (2, 3), (2, 4), (2, 5),
    (3, 9), (3, 12), (3, 13), (3, 15), (4, 5), (4, 10), (4, 12), (6, 12),
    (6, 13), (6, 14), (8, 10), (8, 11), (8, 15), (9, 14), (10, 11),
    (10, 15), (11, 12),
)
FIXTURE_SCORES: Tuple[float, ...] = (
    0.3836118787122623, 0.3246073538959274, 0.933693774651342, 0.6986136330844234,
    0.14372131227396445, 0.34634489199658897, 0.8057547105437244, 0.15552412051480047,
    0.0681391776780027, 0.3181283015058679, 0.42175332408572325, 0.8018573539048459,
    0.019317434426988057, 0.45500211249012407, 0.5575132458220712, 0.012830861135102942,
    0.3018024179002538, 0.06272312666023433, 0.5663153787653439, 0.9317469866437222,
    0.7197882424300003, 0.8492505281829186, 0.543429336754367, 0.382057675906175,
    0.6023362337002148, 0.7299119125797147,
)

T007_FIXTURE_NODES = len(FIXTURE_SKILLS) * len(FIXTURE_CONTEXTS)
T007_FIXTURE_SOURCE_SHA256 = hashlib.sha256(b"t010-t007-fixture-source").hexdigest()
T007_FIXTURE_GRAPH_EDGES: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 0), (1, 2), (2, 1), (2, 0), (0, 2), (3, 4), (4, 3),
)


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def synthetic_signal(nodes: int, *, seed: int = 17) -> np.ndarray:
    rng = np.random.default_rng(seed)
    signal = rng.integers(0, 30, size=(nodes, p01.N_MONTHS)).astype(np.float64)
    if nodes:
        signal[0, :] = 0.0
    for row in range(nodes):
        signal[row, :] += float(row % 3)
    return signal


def write_demand(path: Path, keys: Sequence[Sequence[int]], signal: np.ndarray) -> Path:
    import pandas as pd

    key_array = np.asarray(keys, dtype=np.int64)
    values = np.asarray(signal, dtype=np.float64)
    frame: Dict[str, Any] = {
        "r0_id": key_array[:, 0],
        "skill_id": key_array[:, 1],
    }
    for index, month in enumerate(p01.MONTHS):
        frame[month] = values[:, index]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(frame).to_parquet(path, index=False)
    return path


def fixture_data(path: Path) -> Dict[str, Any]:
    """Write a complete multi-context r0 demand fixture and return fit data."""
    keys = np.array(
        [(context, skill) for context in FIXTURE_CONTEXTS for skill in FIXTURE_SKILLS],
        dtype=np.int64,
    )
    signal = synthetic_signal(len(keys), seed=71)
    write_demand(path, keys, signal)
    fit = t010_data.load_fit_arrays(stage="fit", demand_path=path)
    return {"path": path, "keys": keys, "signal": signal, "fit": fit}


def build_t009_fixture(root: Path) -> Dict[str, Any]:
    """Write a small T009-shaped graph manifest and return loaded graph inputs."""
    root = Path(root)
    result = t010_graph.write_t009_fixture(
        root,
        FIXTURE_SKILLS,
        FIXTURE_EDGES,
        FIXTURE_SCORES,
        contexts=list(FIXTURE_CONTEXTS),
    )
    frozen = t010_graph.load_frozen_graph(
        root,
        formal=False,
        expected_manifest_sha256=result["manifest_sha256"],
        expected_edge_index_sha256=t010_graph.t009_array_sha256(
            np.asarray(FIXTURE_EDGES, dtype=np.int64)
        ),
        expected_edge_score_sha256=t010_graph.t009_array_sha256(
            np.asarray(FIXTURE_SCORES, dtype=np.float64)
        ),
    )
    result.update({"frozen": frozen, "root": root})
    return result


def fixture_report_data(keys: Sequence[Sequence[int]], signal: np.ndarray, *, source_sha256: str) -> Any:
    """Create a ReportData fixture without changing the caller's sentinel state."""
    sentinel = t010_data.TEST_ACCESS
    old_armed = sentinel.armed_stage
    old_log = list(sentinel.decode_log)
    try:
        return t010_data.report_arrays_from_signal(
            keys,
            signal,
            arm=True,
            stage="fixture-report",
            source_sha256=source_sha256,
        )
    finally:
        sentinel._armed_stage = old_armed
        sentinel.decode_log = old_log


def fixture_fit_data(keys: Sequence[Sequence[int]], signal: np.ndarray, *, source_sha256: str) -> Any:
    return t010_data.fit_arrays_from_signal(
        keys, signal, source_sha256=source_sha256, source_path="<T010 T007 fixture>"
    )


def _history_epochs(best_epoch: int, best_mse: float, best_mae: float) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for epoch in range(1, t010_history.T007_EXPECTED_EPOCHS + 1):
        if epoch == best_epoch:
            mse = best_mse
            mae = best_mae
        else:
            distance = abs(epoch - best_epoch)
            mse = best_mse + 50.0 + distance * 25.0
            mae = best_mae + 5.0 + distance * 2.0
        rows.append(
            {
                "epoch": epoch,
                "updates": epoch * protocol.UPDATES_PER_EPOCH,
                "validation_MSE": float(mse),
                "validation_MAE": float(mae),
            }
        )
    return rows


def _condition_noise(seed: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(20000 + seed)
    return {
        "validation": rng.normal(0.0, 1.0, size=(1, T007_FIXTURE_NODES, protocol.HORIZON)),
        "test": rng.normal(0.0, 1.0, size=(4, T007_FIXTURE_NODES, protocol.HORIZON)),
    }


def _alpha_factor(condition: t010_history.HistoricalCondition) -> float:
    if condition.method == "self":
        return 0.35
    return 0.8 if condition.alpha == 0.5 else 1.35


def _model_state(condition: t010_history.HistoricalCondition) -> Dict[str, Any]:
    import torch

    rng = np.random.default_rng(
        90000
        + condition.model_seed * 1000
        + int(condition.alpha * 10)
        + (0 if condition.graph_seed is None else condition.graph_seed)
        + (0 if condition.method == "self" else 10)
        + (0 if condition.repeat == "a" else 100)
    )
    state: Dict[str, Any] = {}
    for name, shape in t010_history._T007_MODEL_SHAPES.items():
        values = rng.normal(0.0, 0.05, size=shape).astype(np.float32)
        state[name] = torch.from_numpy(values.copy())
    return state


def _manifest(root: Path) -> Dict[str, Any]:
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            relative = path.relative_to(root).as_posix()
            # The fixture helper archive is written after the manifest and is
            # intentionally analogous to the real run's external baseline file.
            if relative.endswith(".tar.gz"):
                continue
            files[relative] = _hash(path.read_bytes())
    payload = {
        "kind": "t007-manifest",
        "scientific_version": t010_history.T007_SCIENTIFIC_VERSION,
        "files": files,
    }
    payload["manifest_id"] = protocol.content_sha256(payload)
    _write_json(root / "manifest.json", payload)
    return payload


def build_t007_fixture(
    root: Path,
    *,
    create_sharedridge_archive: bool = True,
    source_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a small complete T007-format r0 run (54 conditions) for tests."""
    import torch
    from benchmark.multivariate_time_series.published_graph_comparison import report as t007_report

    root = Path(root)
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    for directory in ("fits", "cost", "graph", "validation", "report"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    keys = np.asarray(
        [(context, skill) for context in FIXTURE_CONTEXTS for skill in FIXTURE_SKILLS],
        dtype=np.int64,
    )
    signal = synthetic_signal(T007_FIXTURE_NODES, seed=71)
    node_keys_sha = t010_data.node_keys_sha256(keys)
    source_sha = source_sha256 or T007_FIXTURE_SOURCE_SHA256
    fit_data = fixture_fit_data(keys, signal, source_sha256=source_sha)
    report_data = fixture_report_data(keys, signal, source_sha256=source_sha)
    validation_targets = fit_data.arrays.validation_targets
    test_targets = report_data.test_targets

    graph_edges = np.asarray(T007_FIXTURE_GRAPH_EDGES, dtype=np.int64)
    graph_coverage = np.zeros(T007_FIXTURE_NODES, dtype=bool)
    graph_coverage[np.unique(graph_edges.reshape(-1))] = True
    activity_masks = t010_data.training_masks(signal[:, : p01.TRAIN_OBSERVATION_MONTH_COUNT])
    scale = fit_data.scale
    protocol_docs = [
        {"path": rel, "sha256": protocol.PROTOCOL_DOCUMENT_SHA256[rel]}
        for rel in (
            "research/phases/P02/t007-published-graph-protocol.md",
            "research/phases/P02/protocol.md",
            "research/phases/P01/protocol.md",
        )
    ]
    data_identity = {
        "dataset": "r0",
        "mode": "count",
        "model": "GRU",
        "scientific_version": t010_history.T007_SCIENTIFIC_VERSION,
        "key_columns": ["r0_id", "skill_id"],
        "nodes": T007_FIXTURE_NODES,
        "node_keys_sha256": node_keys_sha,
        "source_sha256": source_sha,
        "decoded_months": list(protocol.FIT_OBSERVATION_MONTHS),
        "train_starts": list(protocol.TRAIN_STARTS),
        "validation_starts": list(protocol.VALIDATION_STARTS),
        "test_starts": list(protocol.TEST_STARTS),
    }
    settings = {
        "hidden_size": 32,
        "layers": 1,
        "node_chunk": 2048,
        "device": "cuda",
        "dtype": "float32",
        "deterministic_algorithms": True,
        "cudnn_deterministic": True,
        "tf32": False,
        "epoch_override": None,
        "threads": 1,
    }
    graph_identity = {
        "dataset": "r0",
        "published": True,
        "source_sha256": hashlib.sha256(b"t010-t007-fixture-graph").hexdigest(),
        "columns": ["r0_id", "row_id", "col_id"],
        "nodes": T007_FIXTURE_NODES,
        "node_keys_sha256": node_keys_sha,
        "raw_rows": int(len(graph_edges)),
        "unique_edges": int(len(graph_edges)),
        "edges_sha256": hashlib.sha256(graph_edges.tobytes()).hexdigest(),
        "symmetry_rate": 1.0,
        "block_diagonal": True,
        "coverage_definition_id": "p1-count-L6-H3-context-qualified-nonself-endpoints-v1",
        "coverage_sha256": t010_history.report_array_sha256(graph_coverage.astype(np.uint8)),
        "covered_nodes": int(graph_coverage.sum()),
    }
    run_json = {
        "kind": "t007-run",
        "scientific_version": t010_history.T007_SCIENTIFIC_VERSION,
        "task_id": t010_history.T007_TASK_ID,
        "change": "add-published-graph-comparison",
        "purpose": "formal",
        "run_id": t010_history.T007_R0_RUN_ID,
        "dataset": "r0",
        "data": data_identity,
        "settings": settings,
        "protocol": {
            "scientific_version": t010_history.T007_SCIENTIFIC_VERSION,
            "documents": protocol_docs,
        },
        "graph": graph_identity,
        "created_at": "2026-12-12T15:41:28+0800",
    }
    _write_json(root / "run.json", run_json)
    preflight = {
        "kind": "t007-preflight",
        "status": "pass",
        "dataset": "r0",
        "run_id": t010_history.T007_R0_RUN_ID,
        "scientific_version": t010_history.T007_SCIENTIFIC_VERSION,
        "data_identity": data_identity,
        "settings": settings,
        "graph_identity": graph_identity,
        "checks": {
            "status": "pass",
            "data": {
                "pass": True,
                "node_keys_sha256": node_keys_sha,
                "nodes": T007_FIXTURE_NODES,
                "observation_months": list(protocol.FIT_OBSERVATION_MONTHS),
                "training_rms": {
                    **t010_data.training_rms(fit_data.arrays.preprocessing_values),
                    "scale": scale,
                },
                "test_month_count_decoded": 0,
                "fit_arrays_asserted_no_test_labels": True,
            },
            "parameter_count": {"observed": 3459},
            "probe": {"status": "pass"},
            "resources": {"status": "pass"},
        },
    }
    _write_json(root / "preflight.json", preflight)
    _write_json(root / "graph" / "r0.json", {"identity": graph_identity})
    _write_json(
        root / "graph" / "r0-masks.json",
        {name: np.asarray(mask).tolist() for name, mask in activity_masks.items()},
    )
    with open(root / "graph" / "r0-inputs.npz", "wb") as handle:
        np.savez(
            handle,
            node_keys=keys,
            edges=graph_edges,
            coverage=graph_coverage,
        )
    (root / "source-commit.txt").write_text(t010_history.T007_SOURCE_COMMIT + "\n")
    source_paths = [
        "benchmark/multivariate_time_series/published_graph_comparison/model.py",
        "benchmark/multivariate_time_series/published_graph_comparison/engine.py",
        "benchmark/multivariate_time_series/published_graph_comparison/data.py",
        "benchmark/multivariate_time_series/published_graph_comparison/protocol.py",
        "benchmark/nograph_baseline/metrics.py",
    ]
    (root / "source-files.txt").write_text(
        "\n".join(
            f"{hashlib.sha1(path.encode()).hexdigest()} {path}" for path in source_paths
        )
        + "\n"
    )

    conditions = t010_history.historical_conditions()
    noise_by_seed = {seed: _condition_noise(seed) for seed in protocol.MODEL_SEEDS}
    validation_predictions: Dict[str, np.ndarray] = {}
    test_predictions: Dict[str, np.ndarray] = {}
    records_by_repeat: Dict[str, List[Dict[str, Any]]] = {"a": [], "b": []}
    for condition_index, condition in enumerate(conditions):
        noise = noise_by_seed[condition.model_seed]
        factor = _alpha_factor(condition)
        if condition.repeat == "b":
            # A b condition repeats its exact a pair for the fixture receipt.
            a_condition = t010_history.HistoricalCondition(
                condition.method,
                condition.alpha,
                condition.model_seed,
                "a",
                condition.graph_seed,
            )
            validation_prediction = validation_predictions[a_condition.slug()]
            test_prediction = test_predictions[a_condition.npz_key()]
        else:
            validation_prediction = (
                validation_targets + factor * noise["validation"]
            ).astype(np.float64)
            test_prediction = (test_targets + factor * noise["test"]).astype(np.float64)
            if condition.method == "self" and condition.model_seed == 0:
                from .. import model as shared_model
                network = shared_model.build_model(seed=0)
                network.load_state_dict(_model_state(condition))
                validation_prediction = shared_model.predict(
                    network, fit_data.arrays.validation_inputs, scale=scale,
                    alpha=0., index=None, chunk=protocol.NODE_CHUNK,
                    contexts=fit_data.arrays.node_keys[:, 0],
                )
        validation_predictions[condition.slug()] = validation_prediction
        test_predictions[condition.npz_key()] = test_prediction
        metrics = p01_metrics.error_metrics(validation_prediction, validation_targets)
        best_epoch = 30 + (condition_index % 17)
        history = _history_epochs(
            best_epoch, float(metrics["MSE"]), float(metrics["MAE"])
        )
        state = _model_state(condition)
        condition_payload = condition.identity_payload()
        record: Dict[str, Any] = {
            "kind": "t007-fit",
            "scientific_version": t010_history.T007_SCIENTIFIC_VERSION,
            "dataset": "r0",
            "method": condition.method,
            "alpha": float(condition.alpha),
            "model_seed": int(condition.model_seed),
            "graph_seed": condition.graph_seed,
            "repeat": condition.repeat,
            "condition": condition_payload,
            "condition_id": condition.condition_id(),
            "identity_id": "fixture-identity-" + condition.condition_id()[:16],
            "status": "completed",
            "scale": float(scale),
            "updates": protocol.UPDATES,
            "completed_epoch": protocol.EPOCHS,
            "budget_epochs": protocol.EPOCHS,
            "history_epochs": protocol.EPOCHS,
            "best": {
                "epoch": best_epoch,
                "updates": best_epoch * protocol.UPDATES_PER_EPOCH,
                "selection_metric": "validation original-unit MSE",
                "tie_break": "earliest epoch on an exact tie",
                "validation_MSE": float(metrics["MSE"]),
                "validation_MAE": float(metrics["MAE"]),
                "reproduction": {"status": "pass", "tolerance": 1e-4},
            },
            "validation": {
                "MAE": float(metrics["MAE"]),
                "MSE": float(metrics["MSE"]),
                "prediction_sha256": t010_history.summary_array_sha256(validation_prediction),
                "shape": list(validation_prediction.shape),
            },
            "parameter_report": {
                "observed": 3459,
                "trainable": 3459,
                "matches_protocol_architecture": True,
                "protocol_expected": 3459,
            },
            "fit_diagnostics": {"fit_learning_passes": True, "checks": {"tail_improvement_at_most_1pct": True}},
            "warnings": [],
        }
        directory = root / "fits" / condition.slug()
        directory.mkdir(parents=True, exist_ok=True)
        _write_json(directory / "summary.json", record)
        with open(directory / "validation-prediction.npz", "wb") as handle:
            np.savez(
                handle,
                prediction=validation_prediction,
                targets=validation_targets,
            )
        checkpoint = {
            "kind": "t007-epoch-checkpoint",
            "scientific_version": t010_history.T007_SCIENTIFIC_VERSION,
            "condition_id": condition.condition_id(),
            "condition": condition_payload,
            "epoch": protocol.EPOCHS,
            "updates": protocol.UPDATES,
            "history": history,
            "best": {
                "epoch": best_epoch,
                "updates": best_epoch * protocol.UPDATES_PER_EPOCH,
                "validation": {
                    "MSE": float(metrics["MSE"]),
                    "MAE": float(metrics["MAE"]),
                },
                "model_state": state,
                "optimizer_state": {},
                "scale": float(scale),
            },
            "scale": float(scale),
            "identity_id": record["identity_id"],
        }
        torch.save(checkpoint, directory / "last.pt")
        record["checkpoint_sha256"] = protocol.sha256_file(directory / "last.pt")
        # The summary must be the identical record, now with checkpoint digest.
        _write_json(directory / "summary.json", record)
        records_by_repeat[condition.repeat].append(record)

    _write_json(
        root / "validation" / "records.json",
        {
            "a": records_by_repeat["a"],
            "b": records_by_repeat["b"],
            "prediction_sha256": {
                condition_slug: record["validation"]["prediction_sha256"]
                for record, condition_slug in zip(
                    records_by_repeat["a"],
                    [
                        condition.slug()
                        for condition in conditions
                        if condition.repeat == "a"
                    ],
                )
            },
        },
    )
    selection = t010_history._recompute_t007_selection(records_by_repeat["a"] + records_by_repeat["b"])
    admission_id = "fixture-t007-admission"
    repetitions: Dict[str, Any] = {}
    for condition in conditions:
        if condition.repeat != "a":
            continue
        a_record = next(r for r in records_by_repeat["a"] if r["condition_id"] == condition.condition_id())
        b_condition = t010_history.HistoricalCondition(
            condition.method, condition.alpha, condition.model_seed, "b", condition.graph_seed
        )
        b_record = next(r for r in records_by_repeat["b"] if r["condition_id"] == b_condition.condition_id())
        repetitions[condition.slug()] = {
            "a_MAE": float(a_record["validation"]["MAE"]),
            "b_MAE": float(b_record["validation"]["MAE"]),
            "normalized_difference": 0.0,
            "max_absolute_prediction_difference": 0.0,
            "tolerance": 1e-4,
            "status": "pass",
        }
    admission = {
        "admission_id": admission_id,
        "kind": "t007-validation-admission",
        "status": "pass",
        "dataset": "r0",
        "scientific_version": t010_history.T007_SCIENTIFIC_VERSION,
        "run_id": t010_history.T007_R0_RUN_ID,
        "frozen": True,
        "test_observations_used": False,
        "selection": selection,
        "learning": {"status": "pass", "self_learning_passes": 3, "self_tail_passes": 3},
        "cohort": {
            "condition_ids": [
                condition.condition_id()
                for condition in conditions
                if condition.repeat == "a"
            ],
            "expected_a": 27,
            "expected_b": 27,
            "observed_a": 27,
            "observed_b": 27,
        },
        "cohort_problems": [],
        "repetition": {
            "status": "pass",
            "device": "cuda",
            "tolerance": 1e-4,
            "entries": repetitions,
            "problems": [],
        },
    }
    _write_json(root / "validation" / "admission.json", admission)

    # Test-stage baseline and frozen-historical predictions.
    last_value = t010_history.last_value(report_data.test_inputs)
    shared_ridge_test = (test_targets + 0.5).astype(np.float64)
    shared_ridge_validation = (
        validation_targets + 0.25
    ).astype(np.float64)
    test_predictions["LastValue"] = last_value
    test_predictions["SharedRidge"] = shared_ridge_test
    report = t007_report.build_report(
        dataset="r0",
        node_keys=keys,
        test_inputs=report_data.test_inputs,
        test_targets=test_targets,
        predictions=test_predictions,
        selection=selection,
        admission=admission,
        coverage=graph_coverage,
        activity_masks=activity_masks,
        evidence_identity={
            "fixture": True,
            "fit_conditions": {"settings": {"device": "cuda"}},
        },
        created_at="2026-12-18T00:00:00+0800",
    )
    with open(root / "report" / "predictions.npz", "wb") as handle:
        np.savez(handle, **test_predictions)
    with open(root / "report" / "evidence.npz", "wb") as handle:
        np.savez(
            handle,
            labels=test_targets,
            keys=keys,
            coverage=graph_coverage,
            **{f"mask_{name}": value for name, value in activity_masks.items()},
        )
    _write_json(root / "report" / "report.json", report)
    manifest = _manifest(root)
    archive_path = None
    if create_sharedridge_archive:
        archive_path = root / "p01-r0-sharedridge-fixture.tar.gz"
        build_sharedridge_archive(
            archive_path,
            fit_data=fit_data,
            report_data=report_data,
            shared_validation=shared_ridge_validation,
            shared_test=shared_ridge_test,
        )
    return {
        "root": root,
        "nodes": T007_FIXTURE_NODES,
        "keys": keys,
        "signal": signal,
        "source_sha256": source_sha,
        "node_keys_sha256": node_keys_sha,
        "expected": {
            "expected_nodes": T007_FIXTURE_NODES,
            "expected_node_keys_sha256": node_keys_sha,
            "expected_source_sha256": source_sha,
        },
        "fit_data": fit_data,
        "report_data": report_data,
        "admission": admission,
        "selection": selection,
        "manifest": manifest,
        "sharedridge_archive": archive_path,
    }


def build_sharedridge_archive(
    path: Path,
    *,
    fit_data: Any,
    report_data: Any,
    shared_validation: Optional[np.ndarray] = None,
    shared_test: Optional[np.ndarray] = None,
    dataset: str = "r0",
    source_sha256: Optional[str] = None,
    node_keys_sha256: Optional[str] = None,
    test_split: Optional[Sequence[int]] = None,
    validation_split: Optional[Sequence[int]] = None,
    test_labels: Optional[np.ndarray] = None,
    validation_labels: Optional[np.ndarray] = None,
    invalid_metric_mae: Optional[float] = None,
    test_labels_used: bool = False,
) -> Path:
    """Write a small frozen-T007 SharedRidge tar.gz archive in the real format."""
    path = Path(path)
    root_name = path.name[: -len(".tar.gz")]
    validation_labels_array = np.asarray(
        validation_labels
        if validation_labels is not None
        else fit_data.arrays.validation_targets,
        dtype=np.float64,
    )
    test_labels_array = np.asarray(
        test_labels if test_labels is not None else report_data.test_targets,
        dtype=np.float64,
    )
    shared_validation = np.asarray(
        shared_validation
        if shared_validation is not None
        else validation_labels_array + 0.25,
        dtype=np.float64,
    )
    shared_test = np.asarray(
        shared_test if shared_test is not None else test_labels_array + 0.5,
        dtype=np.float64,
    )
    last_test = t010_history.last_value(report_data.test_inputs)
    last_validation = t010_history.last_value(fit_data.arrays.validation_inputs)
    train_split = list(protocol.TRAIN_STARTS)
    validation_split = list(validation_split or protocol.VALIDATION_STARTS)
    test_split = list(test_split or protocol.TEST_STARTS)
    all_starts = list(range(28))
    windows_entries = []
    for start in all_starts:
        split = "train" if start in train_split else (
            "validation" if start in validation_split else (
                "test" if start in test_split else "omitted"
            )
        )
        windows_entries.append(
            {
                "start": start,
                "split": split,
                "input_months": list(p01.MONTHS[start : start + 6]),
                "target_months": list(p01.MONTHS[start + 6 : start + 9]),
            }
        )
    windows = {
        "splits": {
            "train": train_split,
            "validation": validation_split,
            "test": test_split,
        },
        "input_length": protocol.INPUT_LENGTH,
        "horizon": protocol.HORIZON,
        "n_windows": len(all_starts),
        "windows": windows_entries,
    }
    provenance = {
        "dataset": dataset,
        "mode": "count",
        "nodes": int(np.asarray(fit_data.arrays.node_keys).shape[0]),
        "node_keys_sha256": node_keys_sha256 or fit_data.identity["node_keys_sha256"],
        "source_sha256": source_sha256 or fit_data.identity["source_sha256"],
        "protocol_version": t010_history.T007_PROTOCOL_VERSION,
        "run_id": root_name,
    }
    methods: Dict[str, Any] = {"validation": {}, "test": {}}
    for split_name, arrays_validation, arrays_test in (
        ("validation", (shared_validation, last_validation), (None, None)),
        ("test", (shared_test, last_test), (None, None)),
    ):
        if split_name == "validation":
            reference_labels = validation_labels_array
        else:
            reference_labels = test_labels_array
        for method_name, prediction in zip(("SharedRidge", "LastValue"), arrays_validation):
            metrics = p01_metrics.error_metrics(prediction, reference_labels)
            metric_payload = {
                key: float(metrics[key])
                for key in (
                    "MAE", "MSE", "RMSE", "absolute_error_sum",
                    "squared_error_sum", "elements", "negative_prediction_ratio",
                )
            }
            metric_payload["status"] = "ok"
            if split_name == "test" and method_name == "SharedRidge" and invalid_metric_mae is not None:
                metric_payload["MAE"] = float(invalid_metric_mae)
            methods[split_name][method_name] = metric_payload
    selection = {
        "test_labels_used_for_selection": False,
        "shared_ridge": {
            "test_labels_used": bool(test_labels_used),
            "selected_alpha": 1.0,
            "selected_lambda": 0.1,
        },
    }
    blobs: Dict[str, bytes] = {
        "provenance.json": _json_bytes(provenance),
        "windows.json": _json_bytes(windows),
        "metrics.json": _json_bytes({"dataset": "r0", "methods": methods}),
        "selection.json": _json_bytes(selection),
    }

    def npy_bytes(array: np.ndarray) -> bytes:
        import io

        buffer = io.BytesIO()
        np.save(buffer, array, allow_pickle=False)
        return buffer.getvalue()

    blobs.update(
        {
            "gold/test.npy": npy_bytes(test_labels_array),
            "gold/validation.npy": npy_bytes(validation_labels_array),
            "predictions/SharedRidge/test.npy": npy_bytes(shared_test),
            "predictions/SharedRidge/validation.npy": npy_bytes(shared_validation),
            "predictions/LastValue/test.npy": npy_bytes(last_test),
            "predictions/LastValue/validation.npy": npy_bytes(last_validation),
        }
    )
    manifest = {
        "algorithm": "sha256",
        "files": {name: _hash(data) for name, data in sorted(blobs.items())},
    }
    blobs["artifacts-sha256.json"] = _json_bytes(manifest)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as archive:
        for name, data in sorted(blobs.items()):
            import io

            info = tarfile.TarInfo(f"{root_name}/{name}")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return path
