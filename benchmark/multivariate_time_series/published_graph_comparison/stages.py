"""Stage orchestration for the T007 published-graph comparison.

Stages are explicit and sequential: ``preflight`` -> ``cost-sample`` -> ``fit`` /
``resume`` -> ``validate`` -> ``report`` -> ``recompute``.  Training and
validation stages only ever receive fit-scoped arrays; the report stage arms the
process-global test-access sentinel after verifying the frozen validation
admission.
"""

from __future__ import annotations

import copy
import datetime
import json
import math
import re
import time
import uuid
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from benchmark.multivariate_time_series.temporal import model as t006_model
from benchmark.multivariate_time_series.temporal import resources as t006_resources
from benchmark.nograph_baseline import metrics as p01_metrics
from benchmark.nograph_baseline import protocol as p01

from . import artifacts
from . import cost
from . import data as t007_data
from . import engine
from . import graph as t007_graph
from . import model as t007_model
from . import protocol
from . import report as t007_report
from . import resources
from . import selection

__all__ = [
    "RunContext",
    "new_run_identity",
    "run_preflight",
    "run_cost_sample",
    "run_fit",
    "run_resume",
    "run_validate",
    "run_report",
    "run_recompute",
]


def _now() -> str:
    return datetime.datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S%z")


def _write_pause(context: RunContext, *, reason: str, detail: Mapping[str, Any]) -> Path:
    path = context.run_dir / "pause.json"
    artifacts.atomic_write_json(
        path,
        {
            "kind": "t007-pause",
            "scientific_version": protocol.SCIENTIFIC_VERSION,
            "dataset": context.dataset,
            "reason": reason,
            "detail": dict(detail),
            "retain_last_complete_epoch": True,
            "created_at": _now(),
        },
    )
    return path


def _save_failed_preflight(context: RunContext, detail: Mapping[str, Any]) -> None:
    payload = {
        "kind": "t007-preflight",
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "dataset": context.dataset,
        "run_id": context.run_id,
        "created_at": _now(),
        "requested_device": context.device,
        "settings": context.settings.payload(),
        "status": "fail",
        "failure": dict(detail),
    }
    payload["preflight_id"] = protocol.content_sha256(payload)
    artifacts.atomic_write_json(context.paths.file("preflight"), payload)


def _supervised(stage):
    @wraps(stage)
    def run(context, *args, **kwargs):
        name = stage.__name__.removeprefix("run_")
        lock = t006_resources.WorkerLock(
            t006_resources.worker_lock_path(context.batch_dir / "ledger.json"),
            {"run_id": context.run_id, "dataset": context.dataset, "stage": name},
        )
        state = lock.acquire(takeover_stale=True)
        if not lock.acquired:
            raise resources.ResourceStop(state["reason"], state)
        try:
            started = time.perf_counter()
            ledger = context.ledger()
            used = ledger.used_seconds(context.dataset)
            remaining = min(
                protocol.COST_LIMITS["group_seconds"][context.dataset] - used,
                protocol.COST_LIMITS["cumulative_seconds"] - ledger.used_seconds(),
            )
        except BaseException:
            lock.release()
            raise
        try:
            with resources.ResourceMonitor() as monitor, resources.stage_budget(remaining, name):
                context._monitor = monitor
                gate = resources.preflight_resource_gate(resources.measure_resources(context.batch_dir))
                if gate["status"] != "pass":
                    raise resources.ResourceStop(
                        "startup resource gate failed",
                        {**gate, "operation": "startup_resource_gate"},
                    )
                context._fit = context._graph = None
                context._controls.clear()
                context._indexes.clear()
                context.check_execution()
                result = stage(context, *args, **kwargs)
                if result.get("status") != "paused":
                    context.check_execution()
                return result
        except (resources.StageTimeout, resources.ResourceStop) as exc:
            detail = {"stage": name, "error": str(exc), **getattr(exc, "detail", {})}
            if name == "preflight":
                _save_failed_preflight(context, detail)
            _write_pause(context, reason="stage_resource_or_budget", detail=detail)
            raise
        finally:
            try:
                context._monitor = None
                ledger = context.ledger()
                billed = ledger.used_seconds(context.dataset) - used
                ledger.charge(
                    f"stage:{name}:{uuid.uuid4().hex}",
                    seconds=max(0.0, time.perf_counter() - started - billed),
                    kind=name, dataset=context.dataset,
                )
                ledger.save()
            finally:
                lock.release()
    return run


def _slug_of(condition: protocol.Condition) -> str:
    return condition.slug()


def _summary_with_checkpoint(
    result: Any, checkpoint: Path
) -> Dict[str, Any]:
    summary = selection.fit_summary(result)
    summary["checkpoint_sha256"] = protocol.sha256_file(checkpoint)
    return summary


@dataclass
class RunContext:
    run_dir: Path
    dataset: str
    device: str = "cpu"
    purpose: str = "development"
    hidden_size: int = protocol.HIDDEN_SIZE
    layers: int = protocol.LAYERS
    node_chunk: int = 2048
    threads: int = 1
    epoch_override: Optional[int] = None
    demand_path: Optional[Path] = None
    graph_path: Optional[Path] = None
    coverage_path: Optional[Path] = None
    run_id: str = ""
    batch_dir: Optional[Path] = None

    def __post_init__(self) -> None:
        protocol.validate_dataset(self.dataset)
        self.run_dir = Path(self.run_dir)
        self.batch_dir = Path(self.batch_dir) if self.batch_dir is not None else self.run_dir
        self.paths = artifacts.RunPaths(self.run_dir)
        self.settings = engine.FitSettings(
            hidden_size=int(self.hidden_size),
            layers=int(self.layers),
            node_chunk=int(self.node_chunk),
            device=self.device,
            threads=int(self.threads),
            purpose=self.purpose,
            epoch_override=self.epoch_override,
        ).validate()
        if self.purpose == "formal":
            if self.device == "cuda" and not protocol.RESOURCE_LIMITS["single_thread"]:
                raise protocol.ProtocolError("formal T007 requires a single CPU worker")
        self._fit: Optional[t007_data.FitData] = None
        self._graph: Optional[t007_graph.PublishedGraph] = None
        self._controls: Dict[int, t007_graph.ShuffledControl] = {}
        self._indexes: Dict[Tuple[str, Optional[int]], t007_model.NeighborIndex] = {}
        self._monitor: Optional[resources.ResourceMonitor] = None

    # -- cached inputs -----------------------------------------------------
    def fit_data(self) -> t007_data.FitData:
        if self._fit is None:
            self._fit = t007_data.load_fit_arrays(
                self.dataset, demand_path=self.demand_path
            )
        return self._fit

    def graph(self) -> t007_graph.PublishedGraph:
        if self._graph is None:
            fit = self.fit_data()
            try:
                self._graph = t007_graph.load_published_graph(
                    self.dataset,
                    fit.arrays.node_keys,
                    graph_path=self.graph_path,
                    coverage_path=self.coverage_path,
                    published=self.purpose == "formal" or self.graph_path is None,
                )
            except t007_graph.GraphError as exc:
                _write_pause(self, reason="published_graph_failure", detail={"error": str(exc)})
                raise
        return self._graph

    def controls(self) -> Dict[int, t007_graph.ShuffledControl]:
        if not self._controls:
            graph = self.graph()
            controls = {}
            try:
                for seed in protocol.SHUFFLE_SEEDS:
                    controls[seed] = t007_graph.build_shuffled_control(
                        graph, seed, cache_dir=self.run_dir / "graph" / "controls"
                    )
                t007_graph.assert_distinct_controls(list(controls.values()))
            except t007_graph.ControlError as exc:
                _write_pause(self, reason="dds_control_failure", detail={
                    "error": str(exc), "diagnostics": exc.diagnostics,
                    "controls": {str(seed): control.audit for seed, control in controls.items()},
                })
                raise
            self._controls = controls
        return self._controls

    def index_for(self, condition: protocol.Condition) -> Optional[t007_model.NeighborIndex]:
        if condition.is_self:
            return None
        key = (condition.method, condition.graph_seed)
        if key not in self._indexes:
            if condition.method == protocol.METHOD_PUBLISHED:
                edges = self.graph().edges
            else:
                edges = self.controls()[int(condition.graph_seed)].edges
            self._indexes[key] = t007_model.neighbor_index(
                edges, int(self.fit_data().arrays.node_count)
            )
        return self._indexes[key]

    def graph_for(self, condition: protocol.Condition) -> Optional[Any]:
        if condition.is_self:
            return None
        if condition.method == protocol.METHOD_PUBLISHED:
            return self.graph()
        return self.controls()[int(condition.graph_seed)]

    def run_identity(self) -> Dict[str, Any]:
        fit = self.fit_data()
        graph = self.graph()
        return {
            "kind": "t007-run",
            "scientific_version": protocol.SCIENTIFIC_VERSION,
            "task_id": protocol.TASK_ID,
            "change": protocol.CHANGE_NAME,
            "dataset": self.dataset,
            "purpose": self.purpose,
            "run_id": self.run_id,
            "created_at": _now(),
            "protocol": protocol.protocol_identity_payload(),
            "data": fit.identity,
            "graph": graph.identity_payload(),
            "settings": self.settings.payload(),
            "runtime": _runtime_identity(self.device),
        }

    # -- helpers -----------------------------------------------------------
    def condition(self, slug: str) -> protocol.Condition:
        for condition in protocol.condition_matrix(self.dataset):
            if condition.slug() == slug:
                return condition
        raise protocol.ProtocolError(
            f"{slug!r} is not a formal T007 condition for {self.dataset}"
        )

    def checkpoint_path(self, condition: protocol.Condition) -> Path:
        return self.paths.fit_checkpoint(condition.slug())

    def ledger(self) -> cost.Ledger:
        return cost.Ledger.load(self.batch_dir / "ledger.json")

    def check_execution(self) -> None:
        resources.check_stage_budget()
        violation = self._monitor.violation if self._monitor is not None else None
        if violation is not None:
            raise resources.ResourceStop(violation["error"], violation)


def new_run_identity(context: RunContext) -> Dict[str, Any]:
    context.paths = artifacts.RunPaths(context.run_dir)
    identity = context.run_identity()
    path = context.paths.file("run")
    if path.is_file():
        existing = artifacts.read_json(path)
        identity["created_at"] = existing.get("created_at")
        if identity != existing:
            raise protocol.ProtocolError("frozen run identity differs from current inputs or runtime")
    artifacts.prepare_run(context.run_dir, identity)
    return identity


# -- preflight -------------------------------------------------------------
def _probe_checks(context: RunContext) -> Dict[str, Any]:
    fit = context.fit_data()
    graph = context.graph()
    arrays = fit.arrays
    index = t007_model.neighbor_index(graph.edges, arrays.node_count)
    model = t007_model.build_model(
        seed=0,
        hidden_size=context.settings.hidden_size,
        layers=context.settings.layers,
        device=context.settings.device,
        threads=context.settings.threads,
    )
    parameter = t007_model.parameter_report(model)
    inputs = np.asarray(arrays.validation_inputs[0], dtype=np.float64)
    targets = np.asarray(arrays.validation_targets[0], dtype=np.float64)
    scale = float(
        protocol.t006_protocol.normalization_scale(
            float(np.sum(arrays.preprocessing_values**2, dtype=np.float64)),
            int(arrays.preprocessing_values.size),
        )
    )
    self_prediction = t007_model.predict_window(
        model,
        inputs,
        scale=scale,
        alpha=0.0,
        index=None,
        chunk=context.settings.node_chunk,
        contexts=arrays.node_keys[:, 0],
        device=context.settings.device,
    )
    zero_alpha_prediction = t007_model.predict_window(
        model,
        inputs,
        scale=scale,
        alpha=0.0,
        index=index,
        chunk=context.settings.node_chunk,
        contexts=arrays.node_keys[:, 0],
        device=context.settings.device,
    )
    alpha_zero_max = float(np.max(np.abs(self_prediction - zero_alpha_prediction)))
    isolated_nodes = np.flatnonzero(index.counts == 0)
    isolated_max = None
    isolated_elements = int(isolated_nodes.size)
    if isolated_nodes.size:
        fused = t007_model.predict_window(
            model,
            inputs,
            scale=scale,
            alpha=1.0,
            index=index,
            chunk=context.settings.node_chunk,
            contexts=arrays.node_keys[:, 0],
            device=context.settings.device,
        )
        isolated_max = float(
            np.max(np.abs(fused[isolated_nodes] - self_prediction[isolated_nodes]))
        )
    chunk_reference = t007_model.predict_window(
        model,
        inputs,
        scale=scale,
        alpha=1.0,
        index=index,
        chunk=max(1, arrays.node_count),
        contexts=arrays.node_keys[:, 0],
        device=context.settings.device,
    )
    chunk_small = t007_model.predict_window(
        model,
        inputs,
        scale=scale,
        alpha=1.0,
        index=index,
        chunk=1,
        contexts=arrays.node_keys[:, 0],
        device=context.settings.device,
    )
    chunk_max = float(np.max(np.abs(chunk_reference - chunk_small)))
    chunk_scale = max(1.0, float(np.max(np.abs(chunk_reference))))
    chunk_relative = chunk_max / chunk_scale

    # Forward, backward and one optimizer step on the selected device.
    model.train()
    optimizer = t007_model.build_optimizer(model)
    optimizer.zero_grad(set_to_none=True)
    denominator = int(arrays.node_count * protocol.HORIZON)
    loss = t007_model.window_squared_error(
        model,
        inputs,
        targets,
        scale=scale,
        alpha=1.0,
        index=index,
        chunk=context.settings.node_chunk,
        contexts=arrays.node_keys[:, 0],
        denominator=denominator,
        device=context.settings.device,
    )
    loss.backward()
    gradient_norm = float(
        torch.nn.utils.clip_grad_norm_(model.parameters(), protocol.GRAD_CLIP_NORM)
    )
    optimizer.step()
    if context.device == "cuda":
        torch.cuda.synchronize()
    probe = {
        "status": "pass",
        "device": context.settings.device,
        "requested_device": context.device,
        "torch_version": _torch_version(),
        "cuda_available": _cuda_available(),
        "cuda_version": _cuda_version(),
        "device_name": _device_name(context.settings.device),
        "dtype": "float32",
        "precision": "float32",
        "deterministic_algorithms": _deterministic_algorithms(),
        "cudnn_deterministic": _cudnn_deterministic(),
        "tf32": False,
        "graph_forward_backward_optimizer": True,
        "graph_forward_backward_loss": float(loss.detach()),
        "graph_pre_clip_norm": gradient_norm,
        "parameter_report": parameter,
    }
    tolerance = protocol.CPU_REPEAT_TOLERANCE if context.device == "cpu" else protocol.CUDA_REPEAT_TOLERANCE
    checks = {
        "alpha_zero_equivalence": {
            "max_absolute_difference": alpha_zero_max,
            "tolerance": tolerance,
            "pass": bool(alpha_zero_max <= tolerance),
        },
        "isolated_node_zero_message": {
            "isolated_nodes": isolated_elements,
            "max_absolute_difference": isolated_max,
            "tolerance": tolerance,
            "pass": bool(isolated_max is None or isolated_max <= tolerance),
        },
        "chunk_boundary_invariance": {
            "max_absolute_difference": chunk_max,
            "relative_difference": chunk_relative,
            "tolerance_relative": 1e-6,
            "pass": bool(chunk_relative <= 1e-6),
        },
        "parameter_count": {
            "observed": parameter["observed"],
            "protocol_expected": protocol.PARAMETER_COUNT,
            "pass": bool(parameter["observed"] == protocol.PARAMETER_COUNT)
            if context.purpose == "formal"
            else True,
        },
    }
    checks["probe"] = probe
    checks["status"] = "pass" if all(
        checks[key]["pass"]
        for key in (
            "alpha_zero_equivalence",
            "isolated_node_zero_message",
            "chunk_boundary_invariance",
            "parameter_count",
        )
    ) else "fail"
    return checks


def _torch_version() -> str:
    try:
        import torch

        return str(torch.__version__)
    except ImportError:  # pragma: no cover
        return "unavailable"


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:  # pragma: no cover
        return False


def _cuda_version() -> Optional[str]:
    try:
        import torch

        return None if torch.version.cuda is None else str(torch.version.cuda)
    except ImportError:  # pragma: no cover
        return None


def _device_name(device: str) -> str:
    try:
        import torch

        if device == "cuda" and torch.cuda.is_available():
            return str(torch.cuda.get_device_name(0))
        return "cpu"
    except ImportError:  # pragma: no cover
        return device


def _deterministic_algorithms() -> bool:
    try:
        import torch

        return bool(torch.are_deterministic_algorithms_enabled())
    except ImportError:  # pragma: no cover
        return False


def _cudnn_deterministic() -> bool:
    try:
        import torch

        return bool(torch.backends.cudnn.deterministic)
    except ImportError:  # pragma: no cover
        return False


def _runtime_identity(device: str) -> Dict[str, Any]:
    import platform
    import torch

    runtime = {
        "torch": str(torch.__version__), "numpy": np.__version__,
        "platform": platform.platform(), "device": _device_name(device),
        "cuda": _cuda_version(), "cudnn": torch.backends.cudnn.version(),
    }
    if device == "cuda" and _cuda_available():
        properties = torch.cuda.get_device_properties(0)
        runtime.update(
            capability=[properties.major, properties.minor],
            total_memory_bytes=int(properties.total_memory),
        )
    return runtime


@_supervised
def run_preflight(context: RunContext) -> Dict[str, Any]:
    if context.purpose == "formal":
        protocol.protocol_document_identities()
    if context.device == "cuda" and not _cuda_available():
        error = "CUDA was requested but is unavailable"
        detail = {"stage": "preflight", "operation": "cuda_availability", "error": error}
        _save_failed_preflight(context, detail)
        _write_pause(context, reason="device_probe_failure", detail=detail)
        raise protocol.ProtocolError(error)
    identity = new_run_identity(context)
    fit = context.fit_data()
    graph = context.graph()
    try:
        controls = context.controls()
    except t007_graph.ControlError as exc:
        path = context.run_dir / "pause.json"
        raise protocol.ProtocolError(
            f"{context.dataset}: DDS v2 control construction failed; the granularity "
            f"is paused with structural evidence at {path}: {exc}"
        ) from exc
    arrays = fit.arrays
    signal = _signal_from_fit(arrays)
    masks = t007_data.training_masks(signal)
    rms = t007_data.training_rms(signal)
    context.check_execution()
    try:
        checks = _probe_checks(context)
    except (resources.ResourceStop, resources.StageTimeout):
        raise
    except (RuntimeError, protocol.ProtocolError) as exc:
        detail = {
            "stage": "preflight",
            "operation": "gru_graph_probe",
            "error": str(exc),
            "error_type": type(exc).__name__,
        }
        _save_failed_preflight(context, detail)
        _write_pause(context, reason="device_probe_failure", detail=detail)
        raise protocol.ProtocolError(f"GRU and graph probe failed: {exc}") from exc
    resource_measure = resources.measure_resources(context.run_dir)
    resource_gate = resources.preflight_resource_gate(resource_measure)
    if resource_gate["status"] != "pass":
        raise resources.ResourceStop(
            "preflight resource gate failed",
            {**resource_gate, "operation": "preflight_resource_gate"},
        )
    data_checks = {
        "nodes": int(arrays.node_count),
        "train_windows": int(arrays.train_inputs.shape[0]),
        "validation_windows": int(arrays.validation_inputs.shape[0]),
        "input_length": int(arrays.train_inputs.shape[2]),
        "horizon": int(arrays.train_targets.shape[2]),
        "observation_months": list(arrays.observation_months),
        "test_month_count_decoded": 0,
        "node_keys_sha256": t007_data.node_keys_sha256(arrays.node_keys),
        "training_rms": rms,
        "activity_groups": sorted(
            name for name in masks if name.startswith("activity_")
        ),
        "fit_arrays_asserted_no_test_labels": True,
        "pass": bool(
            arrays.train_inputs.shape[0] == len(protocol.TRAIN_STARTS)
            and arrays.validation_inputs.shape[0] == len(protocol.VALIDATION_STARTS)
            and arrays.train_inputs.shape[2] == protocol.INPUT_LENGTH
            and arrays.train_targets.shape[2] == protocol.HORIZON
            and int(fit.identity["nodes"]) == arrays.node_count
        ),
    }
    graph_checks = {
        "identity": graph.identity_payload(),
        "coverage_bits_verified_against_bundle": True,
        "bundle_path_is_identity": False,
        "controls": {
            str(seed): control.identity_payload() for seed, control in controls.items()
        },
        "controls_distinct": True,
        "source_sha256": graph.source_sha256,
        "raw_rows": graph.raw_rows,
        "unique_edges": graph.edge_count,
        "covered_nodes": graph.covered_nodes,
        "pass": bool(
            graph.node_count == arrays.node_count
            and np.array_equal(graph.node_keys, arrays.node_keys)
            and (
                not graph.published
                or graph.covered_nodes
                == protocol.PUBLISHED_COVERED_NODES.get(
                    context.dataset, graph.covered_nodes
                )
            )
        ),
    }
    checks.update(
        {
            "data": data_checks,
            "graph": graph_checks,
            "resources": resource_gate,
            "resource_measurement": resource_measure,
            "stage_limits": protocol.run_limits(context.dataset),
            "deferred_cuda_note": (
                "graph forward/backward and the optimizer step ran on the selected "
                "device during this preflight"
            ),
        }
    )
    required = [
        data_checks["pass"],
        graph_checks["pass"],
        checks["status"] == "pass",
        resource_gate["status"] == "pass",
    ]
    checks["status"] = "pass" if all(required) else "fail"
    payload = {
        "kind": "t007-preflight",
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "dataset": context.dataset,
        "created_at": _now(),
        "run_id": context.run_id,
        "run": identity,
        "settings": context.settings.payload(),
        "data_identity": fit.identity,
        "graph_identity": graph.identity_payload(),
        "coverage": {
            "definition_id": protocol.COVERAGE_DEFINITION_ID,
            "covered_nodes": graph.covered_nodes,
            "mask_sha256": protocol.content_sha256(
                np.asarray(graph.coverage, dtype=np.uint8).tolist()
            ),
            "bundle": graph.coverage_bundle,
        },
        "checks": checks,
        "status": checks["status"],
        "matrix": {
            "conditions": protocol.condition_counts(context.dataset),
            "alphas": list(protocol.FUSION_ALPHAS),
            "model_seeds": list(protocol.MODEL_SEEDS),
            "shuffle_seeds": list(protocol.SHUFFLE_SEEDS),
            "epochs": int(
                context.settings.epoch_override or protocol.epochs_for(context.dataset)
            ),
        },
    }
    payload["preflight_id"] = protocol.content_sha256(payload)
    artifacts.atomic_write_json(context.paths.file("preflight"), payload)
    artifacts.atomic_write_json(
        context.paths.graph(context.dataset),
        {
            "identity": graph.identity_payload(),
            "audit": graph.audit,
            "coverage_metadata": graph.coverage_metadata,
            "controls": {
                str(seed): {"identity": control.identity_payload(), "audit": control.audit}
                for seed, control in controls.items()
            },
        },
    )
    artifacts.atomic_write_npz(
        context.run_dir / "graph" / f"{context.dataset}-inputs.npz",
        {
            "edges": graph.edges,
            "coverage": graph.coverage,
            "node_keys": graph.node_keys,
        },
    )
    artifacts.atomic_write_json(
        context.run_dir / "graph" / f"{context.dataset}-masks.json",
        {
            name: np.asarray(mask, dtype=bool).tolist()
            for name, mask in t007_data.training_masks(_signal_from_fit(arrays)).items()
        },
    )
    return payload


def _signal_from_fit(arrays: Any) -> np.ndarray:
    """Reconstruct the 30 decoded months from the fit arrays (no test access)."""
    width = protocol.FIT_OBSERVATION_MONTH_COUNT
    signal = np.zeros((int(arrays.node_count), width), dtype=np.float64)
    for window, start in enumerate(arrays.train_starts):
        signal[:, start : start + protocol.INPUT_LENGTH] = arrays.train_inputs[window]
        signal[
            :, start + protocol.INPUT_LENGTH : start + protocol.INPUT_LENGTH + protocol.HORIZON
        ] = arrays.train_targets[window]
    start = int(arrays.validation_starts[0])
    signal[:, start : start + protocol.INPUT_LENGTH] = arrays.validation_inputs[0]
    signal[
        :, start + protocol.INPUT_LENGTH : start + protocol.INPUT_LENGTH + protocol.HORIZON
    ] = arrays.validation_targets[0]
    return signal


# -- cost samples ----------------------------------------------------------
SAMPLE_CONDITIONS = (
    ("self", protocol.METHOD_SELF, 0.0, None),
    ("published", protocol.METHOD_PUBLISHED, 1.0, None),
    ("shuffled", protocol.METHOD_SHUFFLED, 1.0, 0),
)


def _sample_conditions(dataset: str) -> List[protocol.Condition]:
    return [
        protocol.Condition(
            dataset, method, alpha, 0, "a", graph_seed=graph_seed
        )
        for _, method, alpha, graph_seed in SAMPLE_CONDITIONS
    ]


def _run_sample(
    context: RunContext, condition: protocol.Condition
) -> Dict[str, Any]:
    fit = context.fit_data()
    checkpoint = context.checkpoint_path(condition)
    slug = condition.slug()
    sample_path = context.paths.sample(slug)
    restore = None
    if checkpoint.is_file():
        restore = engine.load_checkpoint(checkpoint)
        expected = engine.checkpoint_identity(
            condition, fit.identity, _condition_graph_identity(context, condition), context.settings,
        )
        if restore.get("identity") != expected:
            raise protocol.ProtocolError(f"sample checkpoint identity differs for {slug}")
        _reconcile_checkpoint(context, condition, restore)
    if restore is not None and sample_path.is_file():
        existing = artifacts.read_json(sample_path)
        if (
            existing.get("condition_slug") == slug
            and int(restore["epoch"]) >= protocol.COST_LIMITS["sample_epochs"]
        ):
            return existing
    sample_epochs = int(protocol.COST_LIMITS["sample_epochs"])
    trajectory_result = _execute_trajectory(
        context, condition, restore=restore, limit=sample_epochs, sample=True,
    )
    if trajectory_result.completed_epoch != sample_epochs:
        raise protocol.ProtocolError(
            f"sample {slug} stopped at epoch {trajectory_result.completed_epoch}"
        )
    ledger = context.ledger()
    t10 = sum(
        entry["seconds"] for entry in ledger.data["segments"].values()
        if entry["condition"] == slug and entry["kind"] in {"sample-epoch", "sample-failure"}
    )
    epoch_seconds = {
        entry["epoch"]: entry["seconds"] for entry in ledger.data["segments"].values()
        if entry["condition"] == slug and entry["kind"] == "sample-epoch"
    }
    sample = cost.sample_record(
        condition=condition,
        t10=t10,
        epoch_seconds=epoch_seconds,
        checkpoint=str(checkpoint),
        target_epochs=int(context.settings.epoch_override or condition.epochs),
    )
    artifacts.atomic_write_json(sample_path, sample)
    artifacts.save_fit(
        context.paths,
        slug=slug,
        summary=_summary_with_checkpoint(trajectory_result, checkpoint),
        validation_prediction=trajectory_result.validation_prediction,
        validation_targets=trajectory_result.validation_targets,
        checkpoint=checkpoint,
    )
    ledger.record_sample(sample)
    ledger.save()
    return sample


@_supervised
def run_cost_sample(context: RunContext) -> Dict[str, Any]:
    preflight = _require_preflight(context)
    previous = _previous_evidence(context)
    if context.dataset != protocol.DATASETS[0] and not previous:
        message = "previous granularity has no comparable completed evidence"
        _write_pause(context, reason="previous_granularity", detail={"error": message})
        raise protocol.ProtocolError(message)
    samples = []
    for condition in _sample_conditions(context.dataset):
        context.check_execution()
        samples.append(_run_sample(context, condition))
    ledger = context.ledger()
    remaining = protocol.condition_matrix(context.dataset)
    other_projections = _stored_projections(context)
    other_projections.pop(context.dataset, None)
    decision = cost.assess_admission(
        dataset=context.dataset,
        samples=samples,
        remaining_conditions=remaining,
        ledger=ledger,
        resource_gate=preflight["checks"]["resources"],
        dataset_projections=other_projections,
        previous_evidence=previous,
    )
    decision.update(
        run_id=context.run_id, preflight_id=preflight["preflight_id"],
        sample_ids={sample["condition_slug"]: protocol.content_sha256(sample) for sample in samples},
        previous_evidence=previous,
    )
    decision["decision_id"] = _receipt_digest(decision, "decision_id")
    context.check_execution()
    artifacts.atomic_write_json(context.paths.decision(context.dataset), decision)
    if decision["pause"] is not None:
        _write_pause(context, reason="cost_or_resource_gate", detail=decision["pause"])
    ledger.record_projection(context.dataset, decision["checks"]["group_projection"])
    ledger.data.setdefault("decisions", {})[context.dataset] = {
        "status": "pass" if decision["admitted"] else "fail",
        "decision_id": decision["decision_id"],
    }
    ledger.save()
    artifacts.manifest(context.paths)
    return decision


def _stored_projections(context: RunContext) -> Dict[str, float]:
    ledger = context.ledger()
    projections: Dict[str, float] = {}
    for name, payload in (ledger.data.get("projections") or {}).items():
        value = payload.get("projected_total_seconds")
        if value is not None:
            projections[name] = float(value)
    return projections


_LINUX_PLATFORM = re.compile(
    r"Linux-(?P<release_and_arch>[A-Za-z0-9._+\-]+)"
    r"-with-(?P<libc>(?:glibc|libc|musl)[0-9]+(?:\.[0-9]+)*)"
)
_LINUX_ARCHITECTURE = re.compile(
    r"x86_64|amd64|i[3-6]86|aarch64|arm64|armv[5-8][a-z]*|"
    r"ppc64le|ppc64|ppc|s390x|riscv64|loongarch64"
)


def _linux_platform_parts(platform_identity: Any) -> Optional[Tuple[str, str, str]]:
    if not isinstance(platform_identity, str):
        return None
    match = _LINUX_PLATFORM.fullmatch(platform_identity)
    if not match:
        return None
    # platform.platform() may also include a processor after the architecture.
    # Accept only a single identifiable architecture, immediately before libc.
    parts = match["release_and_arch"].split("-")
    architecture = parts[-1]
    release = "-".join(parts[:-1])
    if (
        not _LINUX_ARCHITECTURE.fullmatch(architecture)
        or any(_LINUX_ARCHITECTURE.fullmatch(part) for part in parts[:-1])
        or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)+(?:[A-Za-z0-9._+]*)(?:-[A-Za-z0-9._+]+)*", release)
    ):
        return None
    return release, architecture, match["libc"]


def _preceding_runtime_evidence(saved: Any, current: Mapping[str, Any]) -> Optional[Dict[str, str]]:
    if saved == current:
        return {}
    if not isinstance(saved, dict) or {
        key: value for key, value in saved.items() if key != "platform"
    } != {key: value for key, value in current.items() if key != "platform"}:
        return None
    previous = _linux_platform_parts(saved.get("platform"))
    local = _linux_platform_parts(current.get("platform"))
    if previous is None or local is None or previous[1:] != local[1:]:
        return None
    return {"previous": previous[0], "current": local[0]}


def _previous_evidence(context: RunContext) -> Dict[str, Mapping[str, Any]]:
    order = list(protocol.DATASETS)
    index = order.index(context.dataset)
    evidence: Dict[str, Mapping[str, Any]] = {}
    if index == 0:
        return evidence
    previous = order[index - 1]
    root = context.batch_dir if previous == order[0] else context.batch_dir / previous
    paths = artifacts.RunPaths(root)
    refs = [paths.file(key) for key in ("run", "preflight", "admission", "report", "recompute")]
    refs.append(paths.decision(previous))
    try:
        if not all(path.is_file() for path in refs):
            return evidence
        receipts = [artifacts.read_json(path) for path in refs]
    except (OSError, protocol.ProtocolError):
        return evidence
    if not all(isinstance(receipt, dict) for receipt in receipts):
        return evidence
    run, preflight, admission, report, recompute, decision = receipts
    try:
        if not (
            run.get("run_id") == context.run_id and run.get("dataset") == previous
            and run.get("protocol") == protocol.protocol_identity_payload()
            and run.get("purpose") == context.purpose
            and run.get("settings") == context.settings.payload()
            and preflight.get("run") == run and preflight.get("status") == "pass"
            and preflight.get("preflight_id") == _receipt_digest(preflight, "preflight_id")
            and decision.get("run_id") == context.run_id and decision.get("dataset") == previous
            and decision.get("status") == "pass" and decision.get("admitted") is True
            and decision.get("decision_id") == _receipt_digest(decision, "decision_id")
            and decision.get("preflight_id") == preflight["preflight_id"]
            and admission.get("status") == "pass"
            and admission.get("admission_id") == _receipt_digest(admission, "admission_id")
            and report.get("status") == "pass"
            and isinstance(report.get("admission"), dict)
            and report["admission"].get("admission_id") == admission["admission_id"]
            and report.get("report_id") == t007_report.report_digest(report)
            and recompute.get("status") == "pass"
            and recompute.get("saved_report_id") == report["report_id"]
        ):
            return evidence
    except UnicodeEncodeError:
        # JSON can decode escaped lone surrogates that the digest cannot encode.
        return evidence
    kernel_releases = _preceding_runtime_evidence(
        run.get("runtime"), _runtime_identity(context.device)
    )
    if kernel_releases is None:
        return evidence
    predecessor: Dict[str, Any] = {
        "status": "pass", "preflight_id": preflight["preflight_id"],
        "decision_id": decision["decision_id"], "report_id": report["report_id"],
    }
    if kernel_releases:
        predecessor["kernel_releases"] = kernel_releases
    evidence[previous] = predecessor
    return evidence


# -- fit / resume ----------------------------------------------------------
def _adjust_estimates(
    context: RunContext, samples: Sequence[Mapping[str, Any]]
) -> Dict[str, float]:
    ledger = context.ledger()
    sampled = {sample["condition_slug"]: sample for sample in samples}
    self_rate = 2 * float(next(
        sample["steady_state_median_6_10"] for sample in samples
        if sample["condition"]["method"] == protocol.METHOD_SELF
    ))
    graph_rate = 2 * max(
        float(sample["steady_state_median_6_10"]) for sample in samples
        if sample["condition"]["method"] != protocol.METHOD_SELF
    )
    history: Dict[str, List[Tuple[int, float]]] = {}
    for segment in ledger.data["segments"].values():
        if (segment["dataset"] == context.dataset
            and segment["kind"] in {"sample-epoch", "fit-epoch"}
        ):
            history.setdefault(segment["condition"], []).append(
                (segment["epoch"], segment["seconds"])
            )
    observed: Dict[str, List[float]] = {}
    for condition in protocol.condition_matrix(context.dataset):
        recent_fit = sorted(
            history.get(condition.slug(), []), reverse=True
        )[:5]
        if len(recent_fit) == 5 and recent_fit[0][0] > protocol.COST_LIMITS["sample_epochs"]:
            observed.setdefault(condition.method, []).append(
                2 * float(np.median([seconds for _, seconds in recent_fit]))
            )
    estimates: Dict[str, float] = {}
    for condition in protocol.condition_matrix(context.dataset):
        slug = condition.slug()
        completed = max((epoch for epoch, _ in history.get(slug, [])), default=0)
        budget = context.settings.epoch_override or condition.epochs
        sample = sampled.get(slug)
        rate = float(np.median(observed[condition.method])) if condition.method in observed else (
            self_rate if condition.is_self else graph_rate
        )
        if sample is not None and completed == protocol.COST_LIMITS["sample_epochs"]:
            rate = 2 * float(sample["steady_state_median_6_10"])
        estimates[slug] = max(0, budget - completed) * rate
    return estimates


def _refresh_margin(context: RunContext, samples, *, condition=None) -> None:
    ledger = context.ledger()
    estimates = _adjust_estimates(context, samples)
    reserved = sum(estimates.values()) * protocol.COST_LIMITS["reserve_factor"]
    used = ledger.used_seconds(context.dataset)
    group_total = used + reserved
    batch_total = ledger.used_seconds() + reserved
    ledger.record_projection(context.dataset, {
        "used_seconds": used, "remaining_by_condition": estimates,
        "reserved_seconds": reserved, "projected_total_seconds": group_total,
        "batch_projected_total_seconds": batch_total,
    })
    ledger.save()
    _require_margin(context, reserved)
    if condition is not None:
        slug = condition.slug()
        if _trajectory_used(ledger, slug) + estimates[slug] > protocol.COST_LIMITS["fit_seconds"]:
            raise protocol.ProtocolError(f"{slug} exceeds the projected trajectory allowance")


def _require_margin(context: RunContext, projection: float) -> None:
    ledger = context.ledger()
    used = ledger.used_seconds(context.dataset)
    limit = float(protocol.COST_LIMITS["group_seconds"][context.dataset])
    if (used + float(projection) > limit
        or ledger.used_seconds() + float(projection) > protocol.COST_LIMITS["cumulative_seconds"]
    ):
        raise protocol.ProtocolError(
            f"{context.dataset} has only {limit - used:.0f}s of remaining budget; "
            f"the next projection needs {float(projection):.0f}s"
        )


def _condition_graph_identity(context, condition):
    graph = context.graph_for(condition)
    return graph.identity_payload() if graph is not None else None


def _trajectory_used(ledger, slug):
    return sum(segment["seconds"] for segment in ledger.data["segments"].values()
               if segment["condition"] == slug)


def _reconcile_checkpoint(context, condition, payload, *, measured_seconds=None):
    entry = payload.get("ledger_epoch")
    if entry is None:
        return
    epoch = payload["epoch"]
    ledger = context.ledger()
    if ledger.charge(
        f"epoch:{condition.condition_id()}:{epoch}",
        seconds=entry["seconds"] if measured_seconds is None else measured_seconds,
        kind=entry["kind"], dataset=context.dataset, condition=condition.slug(), epoch=epoch,
    ):
        ledger.save()


def _execute_trajectory(context, condition, *, restore, limit, sample=False):
    slug = condition.slug()
    checkpoint = context.checkpoint_path(condition)
    if restore is not None:
        _reconcile_checkpoint(context, condition, restore)
    remaining = (protocol.COST_LIMITS["sample_seconds" if sample else "fit_seconds"]
                 - _trajectory_used(context.ledger(), slug))
    last = time.perf_counter()
    epoch = restore["epoch"] if restore is not None else 0
    failed = False

    def synchronize():
        if context.device == "cuda":
            torch.cuda.synchronize()

    def hook(payload, _elapsed):
        nonlocal last, epoch
        synchronize()
        boundary = time.perf_counter()
        state = dict(payload, ledger_epoch={
            "seconds": boundary - last, "kind": "sample-epoch" if sample else "fit-epoch",
        })
        engine.atomic_torch_save(state, checkpoint)
        epoch = state["epoch"]
        finished = time.perf_counter()
        measured = finished - last
        last = finished
        _reconcile_checkpoint(context, condition, state, measured_seconds=measured)

    try:
        with resources.stage_budget(remaining, slug):
            context.check_execution()
            result = engine.run_trajectory(
                context.fit_data(), condition, settings=context.settings,
                graph=context.graph_for(condition), graph_index=context.index_for(condition),
                restore=restore, limit_epochs=limit, on_checkpoint=hook,
                check_stop=context.check_execution,
            )
            synchronize()
            context.check_execution()
            return result
    except (resources.StageTimeout, resources.ResourceStop, protocol.ProtocolError, KeyboardInterrupt) as exc:
        failed = True
        detail = {
            **getattr(exc, "detail", {}),
            "condition": slug, "last_complete_epoch": epoch, "error": str(exc),
        }
        _write_pause(context, reason="trajectory_failure", detail=detail)
        exc.detail = detail
        raise
    finally:
        ledger = context.ledger()
        ledger.charge(
            f"trajectory-tail:{uuid.uuid4().hex}", seconds=time.perf_counter() - last,
            kind="sample-failure" if sample and failed else "trajectory-tail",
            dataset=context.dataset, condition=slug,
        )
        ledger.save()


@_supervised
def run_fit(
    context: RunContext,
    *,
    max_conditions: Optional[int] = None,
    max_epochs: Optional[int] = None,
) -> Dict[str, Any]:
    decision = _require_decision(context)
    if not decision.get("admitted"):
        raise protocol.ProtocolError(
            "the cost decision did not admit the matrix; fit is refused"
        )
    try:
        _refresh_margin(context, _samples(context))
    except protocol.ProtocolError as exc:
        _write_pause(
            context,
            reason="budget_margin",
            detail={"error": str(exc), "retain_last_complete_epoch": True},
        )
        return {
            "kind": "t007-fit",
            "scientific_version": protocol.SCIENTIFIC_VERSION,
            "dataset": context.dataset,
            "created_at": _now(),
            "completed_conditions": [],
            "processed": 0,
            "paused": {"reason": "budget_margin", "error": str(exc)},
            "status": "paused",
            "ledger_used_seconds": context.ledger().used_seconds(context.dataset),
        }
    fit = context.fit_data()
    samples = _samples(context)
    completed: List[str] = []
    paused: Optional[Dict[str, Any]] = None
    processed = 0
    for condition in protocol.condition_matrix(context.dataset):
        if max_conditions is not None and processed >= max_conditions:
            break
        processed += 1
        slug = condition.slug()
        checkpoint = context.checkpoint_path(condition)
        budget = int(context.settings.epoch_override or condition.epochs)
        resume = None
        if checkpoint.is_file():
            resume = engine.load_checkpoint(checkpoint)
            expected = engine.checkpoint_identity(
                condition, fit.identity, _condition_graph_identity(context, condition), context.settings,
            )
            if resume.get("identity") != expected:
                raise protocol.ProtocolError(f"checkpoint identity differs for {slug}")
            _reconcile_checkpoint(context, condition, resume)
            if int(resume["epoch"]) >= budget:
                summary_path = context.paths.fit_summary(slug)
                existing = (
                    artifacts.read_json(summary_path) if summary_path.is_file() else None
                )
                if existing is None or existing.get("status") != "completed":
                    finalized = engine.finalize_checkpoint(
                        fit,
                        condition,
                        settings=context.settings,
                        graph=context.graph_for(condition),
                        graph_index=context.index_for(condition),
                        restore=resume,
                    )
                    artifacts.save_fit(
                        context.paths,
                        slug=slug,
                        summary=_summary_with_checkpoint(finalized, checkpoint),
                        validation_prediction=finalized.validation_prediction,
                        validation_targets=finalized.validation_targets,
                        checkpoint=checkpoint,
                    )
                completed.append(slug)
                continue
        try:
            _refresh_margin(context, samples, condition=condition)
        except protocol.ProtocolError as exc:
            paused = {
                "reason": "budget_margin",
                "condition": slug,
                "last_complete_epoch": int(resume["epoch"]) if resume else 0,
                "error": str(exc),
            }
            _write_pause(
                context,
                reason="budget_margin",
                detail={
                    "condition": slug,
                    "last_complete_epoch": paused["last_complete_epoch"],
                    "error": str(exc),
                    "retain_last_complete_epoch": True,
                },
            )
            break
        limit = None
        if max_epochs is not None:
            limit = min(budget, int(resume["epoch"]) + int(max_epochs)) if resume else int(max_epochs)
        try:
            result = _execute_trajectory(context, condition, restore=resume, limit=limit)
        except (resources.StageTimeout, resources.ResourceStop, protocol.ProtocolError) as exc:
            paused = artifacts.read_json(context.run_dir / "pause.json")["detail"]
            paused["reason"] = type(exc).__name__
            break
        summary = _summary_with_checkpoint(result, checkpoint)
        artifacts.save_fit(
            context.paths,
            slug=slug,
            summary=summary,
            validation_prediction=result.validation_prediction,
            validation_targets=result.validation_targets,
            checkpoint=checkpoint,
        )
        if result.status == "completed":
            completed.append(slug)
        else:
            paused = {
                "reason": result.pause.get("reason") if result.pause else "paused",
                "condition": slug,
                "last_complete_epoch": result.completed_epoch,
                "detail": result.pause,
            }
            break
    artifacts.manifest(context.paths)
    payload = {
        "kind": "t007-fit",
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "dataset": context.dataset,
        "created_at": _now(),
        "completed_conditions": completed,
        "processed": processed,
        "paused": paused,
        "status": "pass" if paused is None else "paused",
        "ledger_used_seconds": context.ledger().used_seconds(context.dataset),
    }
    artifacts.atomic_write_json(context.run_dir / "fit-result.json", payload)
    return payload


@_supervised
def run_resume(
    context: RunContext, *, slug: str, max_epochs: Optional[int] = None
) -> Dict[str, Any]:
    decision = _require_decision(context)
    if not decision.get("admitted"):
        raise protocol.ProtocolError("the cost decision does not admit a resume")
    try:
        _refresh_margin(context, _samples(context), condition=context.condition(slug))
    except protocol.ProtocolError as exc:
        _write_pause(
            context,
            reason="budget_margin",
            detail={"error": str(exc), "retain_last_complete_epoch": True},
        )
        raise
    condition = context.condition(slug)
    checkpoint = context.checkpoint_path(condition)
    payload = engine.load_checkpoint(checkpoint)
    identity = engine.checkpoint_identity(
        condition,
        context.fit_data().identity,
        context.graph_for(condition).identity_payload() if context.graph_for(condition) else None,
        context.settings,
    )
    if payload.get("identity") != identity:
        raise protocol.ProtocolError(
            "checkpoint identity differs from the current data, graph, device or settings"
        )
    budget = int(context.settings.epoch_override or condition.epochs)
    if int(payload["epoch"]) >= budget:
        return {
            "status": "already_complete",
            "condition": slug,
            "epoch": int(payload["epoch"]),
            "budget": budget,
        }
    limit = None if max_epochs is None else min(budget, int(payload["epoch"]) + int(max_epochs))
    result = _execute_trajectory(context, condition, restore=payload, limit=limit)
    artifacts.save_fit(
        context.paths,
        slug=slug,
        summary=_summary_with_checkpoint(result, checkpoint),
        validation_prediction=result.validation_prediction,
        validation_targets=result.validation_targets,
        checkpoint=checkpoint,
    )
    artifacts.manifest(context.paths)
    return {
        "status": result.status,
        "condition": slug,
        "epoch": result.completed_epoch,
        "budget": result.budget_epochs,
        "updates": result.updates,
        "pause": result.pause,
    }


# -- validate --------------------------------------------------------------
def _records(context: RunContext) -> Tuple[List[Dict[str, Any]], Dict[str, np.ndarray], List[Dict[str, Any]], Dict[str, np.ndarray]]:
    """Load a/b validation summaries and predictions keyed by the a slug."""
    context.graph()
    context.controls()
    records_a: List[Dict[str, Any]] = []
    records_b: List[Dict[str, Any]] = []
    predictions_a: Dict[str, np.ndarray] = {}
    predictions_b: Dict[str, np.ndarray] = {}
    a_slug_by_axes: Dict[Tuple[Any, ...], str] = {}
    for condition in protocol.condition_matrix(context.dataset):
        slug = condition.slug()
        summary_path = context.paths.fit_summary(slug)
        if not summary_path.is_file():
            continue
        summary = artifacts.read_json(summary_path)
        bundle_path = context.paths.fit_validation(slug).with_suffix(".npz")
        if not bundle_path.is_file():
            continue
        try:
            with np.load(bundle_path, allow_pickle=False) as bundle:
                prediction = np.asarray(bundle["prediction"])
                targets = np.asarray(bundle["targets"])
            _verify_fit_evidence(context, condition, summary, prediction, targets)
        except (protocol.ProtocolError, ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
            raise protocol.ProtocolError(f"invalid validation evidence for {slug}: {exc}") from exc
        axes = (condition.method, float(condition.alpha), int(condition.model_seed), condition.graph_seed)
        if condition.repeat == "a":
            records_a.append(summary)
            predictions_a[slug] = prediction
            a_slug_by_axes[axes] = slug
        else:
            records_b.append(summary)
            predictions_b[a_slug_by_axes.get(axes, slug)] = prediction
    return records_a, predictions_a, records_b, predictions_b


def _verify_fit_evidence(context, condition, summary, prediction, targets) -> None:
    checkpoint = context.checkpoint_path(condition)
    if not checkpoint.is_file() or summary.get("checkpoint_sha256") != protocol.sha256_file(checkpoint):
        raise protocol.ProtocolError("checkpoint is missing or does not match its saved hash")
    payload = engine.load_checkpoint(checkpoint)
    model = _load_best_model(context, condition, payload=payload)
    budget = context.settings.epoch_override or protocol.epochs_for(context.dataset)
    history = payload["history"]
    updates = budget * protocol.UPDATES_PER_EPOCH
    expected = {
        "kind": "t007-fit", "scientific_version": protocol.SCIENTIFIC_VERSION,
        "dataset": condition.dataset, "method": condition.method, "alpha": condition.alpha,
        "model_seed": condition.model_seed, "graph_seed": condition.graph_seed,
        "repeat": condition.repeat,
        "condition": condition.identity_payload(), "condition_id": condition.condition_id(),
        "identity_id": protocol.content_sha256(payload["identity"]),
        "status": "completed", "completed_epoch": budget, "budget_epochs": budget,
        "history_epochs": budget, "updates": updates,
    }
    if (any(summary.get(key) != value for key, value in expected.items())
        or payload["identity_id"] != expected["identity_id"]
        or payload["epoch"] != budget or payload["updates"] != updates or len(history) != budget
    ):
        raise protocol.ProtocolError("trajectory identity or fixed budget differs")
    for epoch, record in enumerate(history, start=1):
        if (record["epoch"] != epoch or record["updates"] != epoch * protocol.UPDATES_PER_EPOCH
            or not all(np.isfinite(record[key]) for key in (
                "validation_MSE", "validation_MAE", "online_train_loss_mixed_parameters",
                "pre_clip_norm_max", "wall_seconds",
            ))
        ):
            raise protocol.ProtocolError(f"invalid history at epoch {epoch}")
    selected = min(history, key=lambda row: row["validation_MSE"])
    best = payload["best"]
    summary_best = summary["best"]
    if (best["epoch"] != selected["epoch"] or summary_best["epoch"] != selected["epoch"]
        or best["updates"] != selected["updates"] or summary_best["updates"] != selected["updates"]
        or summary_best["reproduction"]["status"] != "pass"
    ):
        raise protocol.ProtocolError("selected checkpoint differs from complete validation history")
    arrays = context.fit_data().arrays
    if (not np.array_equal(targets, arrays.validation_targets)
        or prediction.shape != targets.shape or not np.isfinite(prediction).all()
        or summary["validation"]["prediction_sha256"] != _array_sha256(prediction)
        or summary["validation"]["shape"] != list(prediction.shape)
    ):
        raise protocol.ProtocolError("validation arrays differ from frozen evidence")
    scale = _scale(context)
    if any(value != scale for value in (summary["scale"], payload["scale"], best["scale"])):
        raise protocol.ProtocolError("checkpoint training scale differs")
    reproduced = t007_model.predict(
        model, arrays.validation_inputs, scale=scale, alpha=condition.alpha,
        index=context.index_for(condition), chunk=context.settings.node_chunk,
        contexts=arrays.node_keys[:, 0], device=context.device,
    )
    tolerance = (protocol.CPU_REPEAT_TOLERANCE if context.device == "cpu"
                 else protocol.CUDA_REPEAT_TOLERANCE)
    if not np.allclose(reproduced, prediction, atol=tolerance, rtol=0):
        raise protocol.ProtocolError("checkpoint did not reproduce saved validation predictions")
    metrics = p01_metrics.error_metrics(prediction, targets)
    for metric in ("MSE", "MAE"):
        history_value = selected[f"validation_{metric}"]
        saved_value = summary["validation"][metric]
        if (best["validation"][metric] != history_value
            or summary_best[f"validation_{metric}"] != history_value
            or not np.isfinite(saved_value)
            or abs(metrics[metric] - saved_value) > tolerance
            or abs(metrics[metric] - history_value) > tolerance
        ):
            raise protocol.ProtocolError(f"validation {metric} differs from checkpoint evidence")


@_supervised
def run_validate(context: RunContext) -> Dict[str, Any]:
    try:
        decision = _require_decision(context)
        if decision.get("admitted") is not True:
            raise protocol.ProtocolError("cost decision did not admit this cohort")
        records_a, predictions_a, records_b, predictions_b = _records(context)
    except protocol.ProtocolError as exc:
        refusal = {
            "kind": "t007-validation-admission", "scientific_version": protocol.SCIENTIFIC_VERSION,
            "dataset": context.dataset, "status": "fail", "frozen": False,
            "test_observations_used": False, "cohort_problems": [str(exc)],
        }
        artifacts.save_admission(context.paths, refusal)
        _write_pause(context, reason="validation_evidence", detail={"error": str(exc)})
        return refusal
    admission = selection.build_admission(
        dataset=context.dataset,
        records=records_a,
        records_b=records_b,
        predictions_a=predictions_a,
        predictions_b=predictions_b,
        device=context.device,
        created_at=_now(),
    )
    admission["run_id"] = context.run_id
    admission["decision_id"] = decision["decision_id"]
    admission["admission_id"] = _receipt_digest(admission, "admission_id")
    artifacts.save_admission(context.paths, admission)
    if admission["status"] != "pass":
        _write_pause(context, reason="validation_failed", detail={
            "admission_id": admission["admission_id"],
            "problems": admission["cohort_problems"],
        })
    artifacts.atomic_write_json(
        context.paths.file("records"),
        {
            "a": records_a,
            "b": records_b,
            "prediction_sha256": {
                slug: _array_sha256(array) for slug, array in {**predictions_a, **predictions_b}.items()
            },
        },
    )
    artifacts.manifest(context.paths)
    return admission


def _array_sha256(array: np.ndarray) -> str:
    import hashlib

    value = np.ascontiguousarray(np.asarray(array, dtype="<f8"))
    digest = hashlib.sha256()
    digest.update(str(tuple(value.shape)).encode("ascii"))
    digest.update(b"\0")
    digest.update(value.tobytes(order="C"))
    return digest.hexdigest()


def _saved_admission(context: RunContext) -> Dict[str, Any]:
    path = context.paths.file("admission")
    if not path.is_file():
        raise protocol.ProtocolError("no validation admission exists for this run")
    return artifacts.read_json(path)


# -- report ----------------------------------------------------------------
def _load_best_model(
    context: RunContext, condition: protocol.Condition, *, payload=None,
) -> t007_model.FusionForecaster:
    if payload is None:
        payload = engine.load_checkpoint(context.checkpoint_path(condition))
    graph_for = context.graph_for(condition)
    expected = engine.checkpoint_identity(
        condition,
        context.fit_data().identity,
        graph_for.identity_payload() if graph_for is not None else None,
        context.settings,
    )
    if payload.get("identity") != expected:
        raise protocol.ProtocolError(
            f"checkpoint identity for {condition.slug()} no longer matches the "
            "frozen data, graph, device or settings"
        )
    best = payload.get("best")
    if not best or best.get("model_state") is None:
        raise protocol.ProtocolError(f"{condition.slug()} has no selected checkpoint")
    model = t007_model.build_model(
        seed=condition.model_seed,
        hidden_size=context.settings.hidden_size,
        layers=context.settings.layers,
        device=context.settings.device,
        threads=context.settings.threads,
    )
    model.load_state_dict(best["model_state"])
    model.eval()
    return model


def _predict_test(
    context: RunContext, report_data: t007_data.ReportData, condition: protocol.Condition
) -> np.ndarray:
    model = _load_best_model(context, condition)
    return t007_model.predict(
        model,
        report_data.test_inputs,
        scale=_scale(context),
        alpha=condition.alpha,
        index=context.index_for(condition),
        chunk=context.settings.node_chunk,
        contexts=report_data.node_keys[:, 0],
        device=context.settings.device,
    )


def _scale(context: RunContext) -> float:
    arrays = context.fit_data().arrays
    return float(
        protocol.t006_protocol.normalization_scale(
            float(np.sum(arrays.preprocessing_values**2, dtype=np.float64)),
            int(arrays.preprocessing_values.size),
        )
    )


def _baseline_predictions(
    context: RunContext,
    report_data: t007_data.ReportData,
    baselines_path: Optional[Path],
    ridge_weights_path: Optional[Path],
    *,
    provenance: Optional[Dict[str, Any]] = None,
) -> Dict[str, np.ndarray]:
    predictions = {"LastValue": t007_report.last_value(report_data.test_inputs)}
    fit = context.fit_data()
    expected = {
        "dataset": context.dataset, "mode": protocol.MODE,
        "node_keys_sha256": t007_data.node_keys_sha256(report_data.node_keys),
    }
    source_sha = fit.identity["source_sha256"]
    if baselines_path is not None and ridge_weights_path is not None:
        raise protocol.ProtocolError("supply one SharedRidge reference")
    receipt: Dict[str, Any]
    if baselines_path is not None:
        path = Path(baselines_path)
        receipt = {"kind": "sealed_predictions", "sha256": protocol.sha256_file(path)}
        if path.name.endswith(".tar.gz"):
            import hashlib
            import io
            import tarfile

            run = path.name.removesuffix(".tar.gz")
            with tarfile.open(path, "r:gz") as archive:
                def read(member: str) -> bytes:
                    handle = archive.extractfile(f"{run}/{member}")
                    if handle is None:
                        raise protocol.ProtocolError(f"missing archive file {member}")
                    with handle:
                        return handle.read()

                hashes = json.loads(read("artifacts-sha256.json"))["files"]

                def checked(member: str) -> bytes:
                    data = read(member)
                    if hashlib.sha256(data).hexdigest() != hashes.get(member):
                        raise protocol.ProtocolError(f"baseline archive digest differs for {member}")
                    return data

                identity = json.loads(checked("provenance.json"))
                split = json.loads(checked("windows.json"))
                if (split["splits"]["test"] != list(protocol.TEST_STARTS)
                    or split["splits"]["train"] != list(protocol.TRAIN_STARTS)
                    or split["splits"]["validation"] != list(protocol.VALIDATION_STARTS)
                    or split["input_length"] != protocol.INPUT_LENGTH
                    or split["horizon"] != protocol.HORIZON
                    or identity.get("source_sha256") != source_sha
                ):
                    raise protocol.ProtocolError("baseline archive data or split differs")
                labels = np.load(io.BytesIO(checked("gold/test.npy")), allow_pickle=False)
                last = np.load(io.BytesIO(checked("predictions/LastValue/test.npy")), allow_pickle=False)
                if not np.array_equal(last, predictions["LastValue"]):
                    raise protocol.ProtocolError("baseline archive LastValue differs")
                shared = np.load(io.BytesIO(checked("predictions/SharedRidge/test.npy")), allow_pickle=False)
                val_labels = np.load(io.BytesIO(checked("gold/validation.npy")), allow_pickle=False)
                val_preds = np.load(
                    io.BytesIO(checked("predictions/SharedRidge/validation.npy")), allow_pickle=False,
                )
                if not np.array_equal(val_labels, fit.arrays.validation_targets):
                    raise protocol.ProtocolError("baseline archive validation labels differ")
                val_scores = p01_metrics.error_metrics(val_preds, val_labels)
                stored_scores = json.loads(checked("metrics.json"))["methods"]["validation"]["SharedRidge"]
                if any(not np.isclose(val_scores[key], stored_scores[key], rtol=1e-12, atol=0)
                       for key in ("MAE", "MSE")):
                    raise protocol.ProtocolError("baseline archive did not reproduce validation MAE/MSE")
                receipt["validation"] = {key: val_scores[key] for key in ("MAE", "MSE")}
        else:
            with np.load(path, allow_pickle=False) as bundle:
                try:
                    identity = json.loads(str(bundle["identity"].reshape(-1)[0]))
                    if (identity.get("windows") != list(protocol.TEST_STARTS)
                        or identity.get("data_sha256") != source_sha
                    ):
                        raise protocol.ProtocolError("sealed baseline data or split differs")
                    shared = np.asarray(bundle["SharedRidge"], dtype=np.float64)
                    labels = np.asarray(bundle["labels"])
                except (KeyError, ValueError) as exc:
                    raise protocol.ProtocolError("invalid sealed baseline bundle") from exc
        if (any(identity.get(key) != value for key, value in expected.items())
            or not np.array_equal(labels, report_data.test_targets)
        ):
            raise protocol.ProtocolError("sealed baseline identity or labels differ")
        receipt.update(identity=identity, windows=list(protocol.TEST_STARTS))
    elif ridge_weights_path is not None:
        from benchmark.nograph_baseline import ridge
        path = Path(ridge_weights_path)
        frozen = artifacts.read_json(path)
        if (any(frozen.get(key) != value for key, value in expected.items())
            or frozen.get("data_sha256") != source_sha
            or frozen.get("test_labels_used") is not False
            or frozen["split"]["train_starts"] != list(protocol.TRAIN_STARTS)
            or frozen["split"]["validation_starts"] != list(protocol.VALIDATION_STARTS)
        ):
            raise protocol.ProtocolError("frozen Ridge data or validation identity differs")
        weights = np.asarray(frozen["model"]["W"], dtype=np.float64)
        bias = np.asarray(frozen["model"]["b"], dtype=np.float64)
        stats = ridge.compute_training_stats(report_data.signal)
        scores = p01_metrics.error_metrics(
            ridge.predict_original(fit.arrays.validation_inputs[0], stats, weights, bias),
            fit.arrays.validation_targets[0],
        )
        if any(not np.isclose(scores[key], frozen["validation"][key], rtol=1e-12, atol=0)
               for key in ("MAE", "MSE")):
            raise protocol.ProtocolError("frozen Ridge did not reproduce validation MAE/MSE")
        shared = np.stack([
            ridge.predict_original(inputs, stats, weights, bias)
            for inputs in report_data.test_inputs
        ])
        receipt = {
            "kind": "frozen_ridge", "sha256": protocol.sha256_file(path),
            "identity": {**expected, "data_sha256": source_sha, "split": frozen["split"]},
            "validation": {key: scores[key] for key in ("MAE", "MSE")},
            "selection": frozen["selection"],
        }
    else:
        raise protocol.ProtocolError(
            "reporting needs either sealed SharedRidge predictions or frozen Ridge weights"
        )
    shared = np.asarray(shared, dtype=np.float64)
    if shared.shape != report_data.test_targets.shape or not np.isfinite(shared).all():
        raise protocol.ProtocolError("SharedRidge predictions differ from the report grid")
    predictions["SharedRidge"] = shared
    if provenance is not None:
        provenance.update(LastValue={"kind": "same_window_input"}, SharedRidge=receipt)
    return predictions


@_supervised
def run_report(
    context: RunContext,
    *,
    baselines_path: Optional[Path] = None,
    ridge_weights_path: Optional[Path] = None,
    report_data: Optional[t007_data.ReportData] = None,
) -> Dict[str, Any]:
    admission = _saved_admission(context)
    if admission.get("status") != "pass":
        raise protocol.ProtocolError(
            "the frozen validation admission did not pass; the report refuses test access"
        )
    decision = _require_decision(context)
    if (admission.get("run_id") != context.run_id
        or admission.get("decision_id") != decision["decision_id"]
        or decision.get("admitted") is not True
    ):
        raise protocol.ProtocolError("validation admission belongs to another run or cost decision")
    records_a, predictions_a, records_b, predictions_b = _records(context)
    verification = selection.verify_admission(
        admission,
        dataset=context.dataset,
        records=records_a + records_b,
        predictions_a=predictions_a,
        predictions_b=predictions_b,
        device=context.device,
    )
    if verification["status"] != "pass":
        raise protocol.ProtocolError(
            "the validation admission cannot be verified: "
            + "; ".join(verification["problems"])
        )
    t007_data.TEST_ACCESS.arm("report")
    try:
        if report_data is None:
            report_data = t007_data.load_report_arrays(
                context.dataset, demand_path=context.demand_path
            )
        if report_data.node_keys.shape != context.fit_data().arrays.node_keys.shape or not np.array_equal(
            report_data.node_keys, context.fit_data().arrays.node_keys
        ):
            raise protocol.ProtocolError(
                "report node order differs from the frozen fit node order"
            )
        if report_data.starts != protocol.TEST_STARTS:
            raise protocol.ProtocolError("report test windows differ from the frozen split")
        if context.purpose == "formal" and (
            report_data.identity.get("source_sha256") != context.fit_data().identity["source_sha256"]
        ):
            raise protocol.ProtocolError("report data differs from the frozen fit source")
        predictions: Dict[str, np.ndarray] = {}
        for condition in protocol.condition_matrix(context.dataset):
            context.check_execution()
            key = t007_report.predict_key(
                condition.method,
                condition.alpha,
                condition.model_seed,
                condition.graph_seed,
            )
            if condition.repeat == "b":
                key = f"repeat-b-{key}"
            predictions[key] = _predict_test(context, report_data, condition)
        baseline_provenance: Dict[str, Any] = {}
        predictions.update(
            _baseline_predictions(
                context, report_data, baselines_path, ridge_weights_path,
                provenance=baseline_provenance,
            )
        )
        if not np.array_equal(
            predictions["LastValue"],
            t007_report.last_value(report_data.test_inputs),
        ):
            raise protocol.ProtocolError("the LastValue baseline is not from this window")
        masks = t007_data.training_masks(report_data.signal)
        report = t007_report.build_report(
            dataset=context.dataset,
            node_keys=report_data.node_keys,
            test_inputs=report_data.test_inputs,
            test_targets=report_data.test_targets,
            predictions=predictions,
            selection=admission["selection"],
            admission=admission,
            coverage=context.graph().coverage,
            activity_masks=masks,
            evidence_identity={
                "run_id": context.run_id,
                "admission_id": admission.get("admission_id"),
                "graph": context.graph().identity_payload(),
                "data": report_data.identity,
                "baselines": baseline_provenance,
                "fit_conditions": {
                    "settings": context.settings.payload(),
                    "protocol": protocol.protocol_identity_payload(),
                    "preflight_id": _require_preflight(context)["preflight_id"],
                    "checkpoints": {
                        record["condition_id"]: record["checkpoint_sha256"]
                        for record in records_a + records_b
                    },
                },
                "cost": {
                    "decision": _require_decision(context),
                    "ledger": context.ledger().data,
                },
            },
            created_at=_now(),
        )
        repetition = report["test_repetition"]
        artifacts.save_report(
            context.paths,
            report,
            predictions,
            labels=report_data.test_targets,
            keys=report_data.node_keys,
            coverage=context.graph().coverage,
            masks=masks,
        )
        if repetition["status"] != "pass":
            _write_pause(context, reason="test_repetition_failed", detail={
                "admission_id": admission["admission_id"],
                "selection": admission["selection"], "repetition": repetition,
            })
        artifacts.manifest(context.paths)
        return report
    finally:
        t007_data.TEST_ACCESS.disarm()


# -- recompute -------------------------------------------------------------
@_supervised
def run_recompute(context: RunContext) -> Dict[str, Any]:
    saved = artifacts.read_json(context.paths.file("report"))
    predictions = artifacts.read_predictions(context.paths.file("report_predictions"))
    with np.load(context.paths.file("report_evidence"), allow_pickle=False) as bundle:
        labels = np.asarray(bundle["labels"])
        keys = np.asarray(bundle["keys"])
        coverage = np.asarray(bundle["coverage"], dtype=np.bool_)
        masks = {
            key[len("mask_") :]: np.asarray(bundle[key])
            for key in bundle.files
            if key.startswith("mask_")
        }
    report_data = t007_data.ReportData(
        test_inputs=np.zeros((len(protocol.TEST_STARTS), keys.shape[0], protocol.INPUT_LENGTH)),
        test_targets=labels,
        signal=np.zeros((keys.shape[0], p01.N_MONTHS)),
        node_keys=keys,
        key_columns=tuple(),
        starts=protocol.TEST_STARTS,
        identity={},
    )
    inputs = np.zeros_like(report_data.test_inputs)
    # The recomputation must not depend on raw observations beyond saved labels;
    # LastValue is supplied from the saved prediction set.
    result = t007_report.recompute_report(
        saved,
        predictions,
        node_keys=keys,
        test_inputs=inputs,
        test_targets=labels,
        selection=saved["selection"],
        coverage=coverage,
        activity_masks=masks,
        evidence_identity=saved.get("evidence", {}).get("identity", {}),
    )
    payload = {
        "kind": "t007-recompute",
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "dataset": context.dataset,
        "created_at": _now(),
        "raw_data_access": False,
        "model_access": False,
        **result,
    }
    artifacts.atomic_write_json(context.paths.file("recompute"), payload)
    return payload


# -- guards ----------------------------------------------------------------
def _receipt_digest(payload: Mapping[str, Any], field: str) -> str:
    return protocol.content_sha256({key: value for key, value in payload.items() if key != field})


def _require_preflight(context: RunContext) -> Dict[str, Any]:
    path = context.paths.file("preflight")
    if not path.is_file():
        raise protocol.ProtocolError("preflight must run before this stage")
    receipt = artifacts.read_json(path)
    if receipt.get("status") != "pass":
        raise protocol.ProtocolError("preflight did not pass")
    identity = context.run_identity()
    identity["created_at"] = receipt.get("run", {}).get("created_at")
    if (receipt.get("run") != identity
        or receipt.get("preflight_id") != _receipt_digest(receipt, "preflight_id")
        or identity != artifacts.read_json(context.paths.file("run"))
        or receipt.get("checks", {}).get("graph", {}).get("controls") != {
            str(seed): control.identity_payload() for seed, control in context.controls().items()
        }
    ):
        raise protocol.ProtocolError("preflight receipt differs from the frozen run, controls or runtime")
    return receipt


def _require_decision(context: RunContext) -> Dict[str, Any]:
    path = context.paths.decision(context.dataset)
    if not path.is_file():
        raise protocol.ProtocolError("cost-sample must run before this stage")
    preflight = _require_preflight(context)
    receipt = artifacts.read_json(path)
    previous = _previous_evidence(context)
    if (preflight.get("status") != "pass"
        or receipt.get("preflight_id") != preflight["preflight_id"]
        or receipt.get("decision_id") != _receipt_digest(receipt, "decision_id")
        or receipt.get("dataset") != context.dataset or receipt.get("run_id") != context.run_id
        or receipt.get("sample_ids") != {
            sample["condition_slug"]: protocol.content_sha256(sample) for sample in _samples(context)
        }
        or (context.dataset != protocol.DATASETS[0] and not previous)
        or receipt.get("previous_evidence") != previous
    ):
        raise protocol.ProtocolError("cost decision differs from preflight, sample or preceding-grain evidence")
    return receipt


def _samples(context: RunContext) -> List[Dict[str, Any]]:
    samples = []
    for condition in _sample_conditions(context.dataset):
        path = context.paths.sample(condition.slug())
        if not path.is_file():
            raise protocol.ProtocolError(
                f"the cost sample for {condition.slug()} is missing"
            )
        samples.append(artifacts.read_json(path))
    return samples
