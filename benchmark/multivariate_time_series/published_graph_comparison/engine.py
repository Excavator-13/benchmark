"""Full-window graph-aware trajectory training, checkpointing and recovery.

One epoch is 19 updates in training-start order 0..18.  For each training window
the complete node graph is encoded, fused and scored before one backward pass,
one global gradient clip and exactly one Adam step.  Validation original-unit MSE
selects the best post-training checkpoint; an exact tie keeps the earlier one.
The best model and optimizer tensors are deep-copied, so later updates cannot
mutate the selected snapshot.

Checkpoints are written at every completed epoch boundary through an atomic
temporary file.  A resume is accepted only for the same frozen condition, data
identity, graph identity, device, precision and chunk setting.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from benchmark.multivariate_time_series.temporal import data as t006_data
from benchmark.multivariate_time_series.temporal import model as t006_model
from benchmark.nograph_baseline import metrics as p01_metrics
from benchmark.nograph_baseline import protocol as p01

from . import data as t007_data
from . import model as t007_model
from . import protocol
from . import resources

__all__ = [
    "PauseRequest",
    "FitSettings",
    "FitResult",
    "Trajectory",
    "run_trajectory",
    "atomic_torch_save",
    "load_checkpoint",
    "checkpoint_identity",
]

MetricMap = Dict[str, float]


class PauseRequest(RuntimeError):
    """Raised by a controller hook to stop while retaining the last complete epoch."""

    def __init__(self, reason: str, detail: Optional[Mapping[str, Any]] = None):
        super().__init__(reason)
        self.reason = reason
        self.detail = dict(detail or {})


@dataclass(frozen=True)
class FitSettings:
    hidden_size: int = protocol.HIDDEN_SIZE
    layers: int = protocol.LAYERS
    node_chunk: int = 2048
    device: str = "cpu"
    threads: int = 1
    purpose: str = "formal"
    #: Development-only smaller budget used by fixtures and dry runs.
    epoch_override: Optional[int] = None

    def validate(self) -> "FitSettings":
        if self.device not in {"cpu", "cuda"}:
            raise protocol.ProtocolError("device must be 'cpu' or 'cuda'")
        if self.threads != 1:
            raise protocol.ProtocolError("T007 runs CPU single-thread; threads must be 1")
        if int(self.node_chunk) <= 0:
            raise protocol.ProtocolError("node_chunk must be a positive integer")
        if self.purpose not in {"formal", "development"}:
            raise protocol.ProtocolError("purpose must be formal or development")
        if self.epoch_override is not None:
            if self.purpose != "development":
                raise protocol.ProtocolError(
                    "a reduced epoch budget is allowed only for development fixtures"
                )
            if int(self.epoch_override) <= 0:
                raise protocol.ProtocolError("epoch_override must be positive")
        if self.purpose == "formal":
            if self.epoch_override is not None:
                raise protocol.ProtocolError("formal T007 uses the fixed epoch budget")
            if int(self.hidden_size) != protocol.HIDDEN_SIZE:
                raise protocol.ProtocolError(
                    f"formal T007 requires hidden size {protocol.HIDDEN_SIZE}"
                )
            if int(self.layers) != protocol.LAYERS:
                raise protocol.ProtocolError(
                    f"formal T007 requires {protocol.LAYERS} layer"
                )
        return self

    def payload(self) -> Dict[str, Any]:
        return {
            "hidden_size": int(self.hidden_size),
            "layers": int(self.layers),
            "node_chunk": int(self.node_chunk),
            "device": self.device,
            "threads": int(self.threads),
            "epoch_override": None if self.epoch_override is None else int(self.epoch_override),
            "dtype": "float32",
            "deterministic_algorithms": True,
            "cudnn_deterministic": True,
            "tf32": False,
        }


@dataclass
class FitResult:
    condition: protocol.Condition
    status: str
    scale: float
    history: List[Dict[str, Any]]
    best: Dict[str, Any]
    best_model_state: Dict[str, torch.Tensor]
    best_optimizer_state: Dict[str, Any]
    validation_prediction: np.ndarray
    validation_targets: np.ndarray
    validation_metrics: MetricMap
    updates: int
    update_records: List[Dict[str, Any]]
    epoch_seconds: List[float]
    parameter_report: Dict[str, Any]
    fit_diagnostics: Dict[str, Any]
    initial_validation: MetricMap
    completed_epoch: int
    budget_epochs: int
    identity: Dict[str, Any]
    identity_id: str
    pause: Optional[Dict[str, Any]] = None
    warnings: List[str] = field(default_factory=list)

    @property
    def paused(self) -> bool:
        return self.status != "completed"


def checkpoint_identity(
    condition: protocol.Condition,
    data_identity: Mapping[str, Any],
    graph_identity: Optional[Mapping[str, Any]],
    settings: FitSettings,
) -> Dict[str, Any]:
    payload = {
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "artifact_format_version": protocol.ARTIFACT_FORMAT_VERSION,
        "condition_id": condition.condition_id(),
        "condition": condition.identity_payload(),
        "dataset": data_identity,
        "graph": dict(graph_identity) if graph_identity is not None else None,
        "settings": settings.payload(),
    }
    return payload


def atomic_torch_save(payload: Mapping[str, Any], path: Path) -> None:
    """Write a torch checkpoint atomically; a crash never leaves a partial file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    import os
    import uuid

    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        torch.save(dict(payload), temporary)
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass


def load_checkpoint(path: Path, *, map_location: str = "cpu") -> Dict[str, Any]:
    target = Path(path)
    if not target.is_file():
        raise protocol.ProtocolError(f"checkpoint does not exist: {target}")
    try:
        payload = torch.load(target, map_location=map_location, weights_only=False)
    except Exception as exc:
        raise protocol.ProtocolError(f"cannot read checkpoint {target.name}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("kind") != "t007-epoch-checkpoint":
        raise protocol.ProtocolError(f"{target.name} is not a T007 epoch checkpoint")
    for key in ("identity", "identity_id", "epoch", "updates", "model_state"):
        if key not in payload:
            raise protocol.ProtocolError(f"{target.name} is missing {key!r}")
    _assert_finite_state(payload["model_state"])
    return payload


def _assert_finite_state(state: Mapping[str, torch.Tensor]) -> None:
    for name, tensor in state.items():
        if not torch.isfinite(tensor).all():
            raise protocol.ProtocolError(
                f"checkpoint model tensor {name!r} contains nonfinite values"
            )


class Trajectory:
    """One deterministic T007 trajectory with graph-aware full-window updates."""

    def __init__(
        self,
        fit: t007_data.FitData,
        condition: protocol.Condition,
        *,
        settings: Optional[FitSettings] = None,
        graph: Optional[Any] = None,
        graph_index: Optional[t007_model.NeighborIndex] = None,
        restore: Optional[Mapping[str, Any]] = None,
        on_checkpoint: Optional[Callable[[Mapping[str, Any], float], None]] = None,
        check_stop: Optional[Callable[[], None]] = None,
        clock: Optional[Callable[[], float]] = None,
        limit_epochs: Optional[int] = None,
    ):
        self.fit = fit
        self.arrays = fit.arrays
        self.arrays.assert_no_test_labels()
        self.condition = condition.validate()
        self.settings = (settings or FitSettings()).validate()
        self.budget_epochs = int(self.settings.epoch_override or self.condition.epochs)
        self.limit_epochs = None if limit_epochs is None else int(limit_epochs)
        if self.limit_epochs is not None and not (
            0 < self.limit_epochs <= self.budget_epochs
        ):
            raise protocol.ProtocolError("limit_epochs must lie inside the fixed budget")
        if self.condition.dataset != self.arrays.dataset:
            raise protocol.ProtocolError("condition dataset and fit arrays differ")
        if self.settings.device == "cuda" and not torch.cuda.is_available():
            raise protocol.ProtocolError("CUDA was requested but is unavailable")
        self.graph = graph
        self.graph_index = graph_index
        if self.condition.uses_graph and graph_index is None:
            raise protocol.ProtocolError(
                f"condition {condition.slug()} needs its graph and incoming-neighbour index"
            )
        if self.condition.is_self and graph_index is not None:
            raise protocol.ProtocolError("the self branch must not aggregate neighbours")
        self.on_checkpoint = on_checkpoint
        self.check_stop = check_stop or (lambda: None)
        self.clock = clock or time.perf_counter
        self.data_identity = dict(fit.identity)
        self.graph_identity = (
            graph.identity_payload() if hasattr(graph, "identity_payload") else None
        )
        self.identity = checkpoint_identity(
            self.condition, self.data_identity, self.graph_identity, self.settings
        )
        self.identity_id = protocol.content_sha256(self.identity)

        self.model = t007_model.build_model(
            seed=self.condition.model_seed,
            hidden_size=self.settings.hidden_size,
            layers=self.settings.layers,
            device=self.settings.device,
            threads=self.settings.threads,
        )
        self.optimizer = t007_model.build_optimizer(self.model)
        self.parameter_report = t007_model.parameter_report(self.model)
        if (
            self.settings.purpose == "formal"
            and self.parameter_report["observed"] != protocol.PARAMETER_COUNT
        ):
            raise protocol.ProtocolError(
                f"formal T007 requires {protocol.PARAMETER_COUNT} parameters, got "
                f"{self.parameter_report['observed']}"
            )
        self.scale = float(
            protocol.t006_protocol.normalization_scale(
                float(np.sum(self.arrays.preprocessing_values**2, dtype=np.float64)),
                int(self.arrays.preprocessing_values.size),
            )
        )
        self.contexts = np.asarray(self.arrays.node_keys[:, 0])
        self.denominator = int(self.arrays.node_count * protocol.HORIZON)
        self.history: List[Dict[str, Any]] = []
        self.scores: Dict[str, Any] = {}
        self.best: Optional[Dict[str, Any]] = None
        self.updates = 0
        self.update_records: List[Dict[str, Any]] = []
        self.epoch_seconds: List[float] = []
        self.completed_epoch = 0
        self.pause: Optional[Dict[str, Any]] = None
        self.warnings: List[str] = []
        self.initial_validation: MetricMap = {}
        self._initial_train_metrics: Optional[Dict[str, float]] = None
        if restore is not None:
            self._restore(restore)

    # -- identity and state ------------------------------------------------
    def state_payload(self, *, kind: str = "t007-epoch-checkpoint") -> Dict[str, Any]:
        return {
            "kind": kind,
            "scientific_version": protocol.SCIENTIFIC_VERSION,
            "artifact_format_version": protocol.ARTIFACT_FORMAT_VERSION,
            "condition_id": self.condition.condition_id(),
            "condition": self.condition.identity_payload(),
            "identity": self.identity,
            "identity_id": self.identity_id,
            "epoch": int(self.completed_epoch),
            "updates": int(self.updates),
            "model_state": t006_model.clone_state_dict(self.model),
            "optimizer_state": t006_model.deepcopy_state(self.optimizer.state_dict()),
            "random_states": t006_model.random_states(self.settings.device),
            "history": [dict(record) for record in self.history],
            "scores": copy.deepcopy(self.scores),
            "update_records": [dict(record) for record in self.update_records],
            "best": _serialize_best(self.best),
            "scale": float(self.scale),
            "initial_validation": dict(self.initial_validation),
            "initial_train_metrics": dict(self._initial_train_metrics or {}),
            "settings": self.settings.payload(),
            "data_identity": self.data_identity,
            "graph_identity": self.graph_identity,
        }

    def _restore(self, payload: Mapping[str, Any]) -> None:
        if payload.get("identity_id") != self.identity_id:
            raise protocol.ProtocolError(
                "checkpoint identity differs from the requested condition, data, "
                "graph, device or chunk setting"
            )
        if int(payload.get("epoch", -1)) < 0:
            raise protocol.ProtocolError("checkpoint epoch is invalid")
        if int(payload["epoch"]) > self.budget_epochs:
            raise protocol.ProtocolError("checkpoint epoch exceeds the fixed budget")
        if int(payload.get("updates", -1)) != int(payload["epoch"]) * protocol.UPDATES_PER_EPOCH:
            raise protocol.ProtocolError(
                "checkpoint update count does not match completed epochs"
            )
        self.model.load_state_dict(payload["model_state"])
        self.optimizer.load_state_dict(
            t006_model.deepcopy_state(payload["optimizer_state"])
        )
        t006_model.restore_random_states(payload["random_states"], self.settings.device)
        self.history = [dict(record) for record in payload["history"]]
        self.scores = copy.deepcopy(payload.get("scores") or {})
        self.update_records = [dict(record) for record in payload["update_records"]]
        self.best = _deserialize_best(payload.get("best"))
        self.completed_epoch = int(payload["epoch"])
        self.updates = int(payload["updates"])
        self.initial_validation = dict(payload.get("initial_validation") or {})
        initial_train = dict(payload.get("initial_train_metrics") or {})
        self._initial_train_metrics = initial_train or None
        if not self.history and self.completed_epoch:
            raise protocol.ProtocolError("checkpoint has no training history")

    # -- metrics -----------------------------------------------------------
    def _metrics(self, prediction: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
        record = p01_metrics.error_metrics(prediction, targets)
        return {"MSE": float(record["MSE"]), "MAE": float(record["MAE"])}

    def _predict(self, inputs: np.ndarray) -> np.ndarray:
        return t007_model.predict(
            self.model,
            inputs,
            scale=self.scale,
            alpha=self.condition.alpha,
            index=self.graph_index,
            chunk=self.settings.node_chunk,
            contexts=self.contexts,
            device=self.settings.device,
            check_stop=self.check_stop,
        )

    def validation_metrics(self) -> MetricMap:
        return self._metrics(
            self._predict(self.arrays.validation_inputs),
            self.arrays.validation_targets,
        )

    def train_metrics(self) -> Dict[str, float]:
        prediction = self._predict(self.arrays.train_inputs)
        return self._metrics(prediction, self.arrays.train_targets)

    # -- training ----------------------------------------------------------
    def _train_epoch(self, epoch: int) -> Tuple[float, int, float]:
        self.model.train()
        loss_total = 0.0
        clipped = 0
        pre_clip_max = 0.0
        for window, start in enumerate(self.arrays.train_starts):
            self.check_stop()
            self.optimizer.zero_grad(set_to_none=True)
            contribution = t007_model.window_squared_error(
                self.model,
                self.arrays.train_inputs[window],
                self.arrays.train_targets[window],
                scale=self.scale,
                alpha=self.condition.alpha,
                index=self.graph_index,
                chunk=self.settings.node_chunk,
                contexts=self.contexts,
                denominator=self.denominator,
                device=self.settings.device,
            )
            self.check_stop()
            contribution.backward()
            self.check_stop()
            loss_total += float(contribution.detach())
            pre_clip = float(
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), protocol.GRAD_CLIP_NORM
                )
            )
            pre_clip_max = max(pre_clip_max, pre_clip)
            was_clipped = pre_clip > protocol.GRAD_CLIP_NORM
            clipped += int(was_clipped)
            self.check_stop()
            self.optimizer.step()
            self.updates += 1
            self.update_records.append(
                {
                    "epoch": int(epoch),
                    "window_start": int(start),
                    "window_index": int(window),
                    "update": int(self.updates),
                    "pre_clip_norm": float(pre_clip),
                    "clipped": bool(was_clipped),
                    "loss_sum": float(contribution.detach()),
                }
            )
            resources.check_stage_budget()
        return loss_total, clipped, pre_clip_max

    def _maybe_select(self, epoch: int, validation: MetricMap) -> None:
        if self.updates <= 0:
            raise protocol.ProtocolError("a checkpoint must have at least one update")
        if self.best is not None and validation["MSE"] >= self.best["validation"]["MSE"]:
            return
        self.best = {
            "epoch": int(epoch),
            "updates": int(self.updates),
            "validation": dict(validation),
            "model_state": t006_model.clone_state_dict(self.model),
            "optimizer_state": t006_model.deepcopy_state(self.optimizer.state_dict()),
            "scale": float(self.scale),
        }

    # -- run ---------------------------------------------------------------
    def run(self) -> FitResult:
        start_epoch = int(self.completed_epoch)
        end_epoch = self.budget_epochs
        if self.limit_epochs is not None:
            end_epoch = min(end_epoch, self.limit_epochs)
        self.check_stop()
        if start_epoch == 0:
            initial_validation = self.validation_metrics()
            self.initial_validation = dict(initial_validation)
            self._initial_train_metrics = self.train_metrics()
        try:
            for epoch in range(start_epoch + 1, end_epoch + 1):
                started = self.clock()
                loss_total, clipped, pre_clip_max = self._train_epoch(epoch)
                validation = self.validation_metrics()
                elapsed = max(0.0, float(self.clock() - started))
                self._maybe_select(epoch, validation)
                self.completed_epoch = epoch
                record = {
                    "epoch": int(epoch),
                    "updates": int(self.updates),
                    "validation_MSE": float(validation["MSE"]),
                    "validation_MAE": float(validation["MAE"]),
                    "online_train_loss_mixed_parameters": float(loss_total),
                    "clipped_updates": int(clipped),
                    "pre_clip_norm_max": float(pre_clip_max),
                    "wall_seconds": elapsed,
                }
                self.history.append(record)
                self.epoch_seconds.append(elapsed)
                self.check_stop()
                elapsed = max(0.0, float(self.clock() - started))
                self.history[-1]["wall_seconds"] = elapsed
                self.epoch_seconds[-1] = elapsed
                if self.on_checkpoint is not None:
                    self.on_checkpoint(self.state_payload(), elapsed)
                resources.check_stage_budget()
        except PauseRequest as exc:
            self.pause = {"reason": exc.reason, "detail": dict(exc.detail)}
        return self._finish()

    def _finish(self) -> FitResult:
        if self.best is None:
            raise protocol.ProtocolError(
                "no validation checkpoint was selected; the trajectory is unusable"
            )
        best = self.best
        self.model.load_state_dict(best["model_state"])
        reproduced = self.validation_metrics()
        tolerance = 1e-6 if self.settings.device == "cpu" else 1e-4
        differences = {
            key: abs(float(reproduced[key]) - float(best["validation"][key]))
            for key in ("MSE", "MAE")
        }
        reproduction = {
            "saved": dict(best["validation"]),
            "reevaluated": dict(reproduced),
            "absolute_differences": differences,
            "tolerance": tolerance,
            "status": "pass" if all(v <= tolerance for v in differences.values()) else "fail",
        }
        validation_prediction = self._predict(self.arrays.validation_inputs)
        best_train = self.train_metrics()
        initial_train = dict(self._initial_train_metrics or {})
        initial_validation = dict(self.initial_validation)
        zero_mae = float(
            np.mean(np.abs(np.asarray(self.arrays.validation_targets, dtype=np.float64)))
        )
        diagnostics = _learning_diagnostics(
            condition=self.condition,
            epochs=self.budget_epochs,
            history=self.history,
            initial_train=initial_train,
            best_train=best_train,
            initial_validation=initial_validation,
            best_validation=reproduced,
            zero_mae=zero_mae,
        )
        if reproduction["status"] != "pass":
            self.warnings.append(
                "the selected checkpoint did not reproduce its validation metrics "
                f"within {tolerance}"
            )
        if self.completed_epoch < self.budget_epochs:
            self.warnings.append(
                f"trajectory stopped at epoch {self.completed_epoch} of "
                f"{self.budget_epochs}"
            )
        return FitResult(
            condition=self.condition,
            status=(
                "sample"
                if self.limit_epochs is not None and self.completed_epoch == self.limit_epochs
                else ("completed" if self.pause is None else "paused")
            ),
            scale=self.scale,
            history=[dict(record) for record in self.history],
            best={
                "epoch": int(best["epoch"]),
                "updates": int(best["updates"]),
                "validation": dict(best["validation"]),
                "selection_metric": "validation original-unit MSE",
                "tie_break": "earliest epoch on an exact tie",
                "scale": float(best["scale"]),
                "reproduction": reproduction,
            },
            best_model_state=best["model_state"],
            best_optimizer_state=best["optimizer_state"],
            validation_prediction=validation_prediction,
            validation_targets=np.asarray(self.arrays.validation_targets, dtype=np.float64),
            validation_metrics=reproduced,
            updates=int(self.updates),
            update_records=[dict(record) for record in self.update_records],
            epoch_seconds=list(self.epoch_seconds),
            parameter_report=dict(self.parameter_report),
            fit_diagnostics=diagnostics,
            initial_validation=initial_validation,
            completed_epoch=int(self.completed_epoch),
            budget_epochs=int(self.budget_epochs),
            identity=dict(self.identity),
            identity_id=self.identity_id,
            pause=self.pause,
            warnings=list(self.warnings),
        )


def _serialize_best(best: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    if best is None:
        return None
    return {
        "epoch": int(best["epoch"]),
        "updates": int(best["updates"]),
        "validation": dict(best["validation"]),
        "model_state": t006_model.deepcopy_state(best["model_state"]),
        "optimizer_state": t006_model.deepcopy_state(best["optimizer_state"]),
        "scale": float(best["scale"]),
    }


def _deserialize_best(best: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    if best is None:
        return None
    return {
        "epoch": int(best["epoch"]),
        "updates": int(best["updates"]),
        "validation": dict(best["validation"]),
        "model_state": t006_model.deepcopy_state(best["model_state"]),
        "optimizer_state": t006_model.deepcopy_state(best["optimizer_state"]),
        "scale": float(best["scale"]),
    }


def _learning_diagnostics(
    *,
    condition: protocol.Condition,
    epochs: int,
    history: Sequence[Mapping[str, Any]],
    initial_train: Mapping[str, float],
    best_train: Mapping[str, float],
    initial_validation: Mapping[str, float],
    best_validation: Mapping[str, float],
    zero_mae: float,
) -> Dict[str, Any]:
    """T006-style learning checks plus the T007 tail and graph anomaly record."""
    def relative(initial: Optional[float], final: Optional[float]) -> Optional[float]:
        if initial is None or final is None or not np.isfinite(initial) or initial <= 0:
            return None
        return float((float(initial) - float(final)) / float(initial))

    train_reduction = relative(initial_train.get("MSE"), best_train.get("MSE"))
    validation_reduction = relative(
        initial_validation.get("MSE"), best_validation.get("MSE")
    )
    zero_gain = None
    if zero_mae > 0 and np.isfinite(zero_mae):
        zero_gain = float((zero_mae - float(best_validation["MAE"])) / zero_mae)
    epochs = int(epochs)
    tail_start = int(round(epochs * 0.8))
    best_at_tail = None
    for record in history:
        if int(record["epoch"]) <= tail_start:
            value = float(record["validation_MSE"])
            best_at_tail = value if best_at_tail is None else min(best_at_tail, value)
    final_best = float(best_validation["MSE"])
    if best_at_tail is None:
        tail_relative = None
        tail_pass = False
    elif best_at_tail <= 0:
        tail_relative = 0.0
        tail_pass = True
    else:
        tail_relative = float((best_at_tail - final_best) / max(1e-12, best_at_tail))
        tail_pass = bool(tail_relative <= 0.01)
    checks = {
        "train_reduction_at_least_10pct": bool(
            train_reduction is not None and train_reduction >= 0.10
        ),
        "validation_reduction_at_least_5pct": bool(
            validation_reduction is not None and validation_reduction >= 0.05
        ),
        "zero_mae_gain_at_least_5pct": bool(zero_gain is not None and zero_gain >= 0.05),
        "tail_improvement_at_most_1pct": bool(tail_pass),
    }
    return {
        "stage": "fit",
        "test_labels_used": False,
        "initial": {
            "train": dict(initial_train),
            "validation": dict(initial_validation),
            "zero_validation_MAE": float(zero_mae),
        },
        "best": {"train": dict(best_train), "validation": dict(best_validation)},
        "reductions": {
            "train_relative": train_reduction,
            "validation_relative": validation_reduction,
            "zero_MAE_relative": zero_gain,
        },
        "tail": {
            "definition": "best validation MSE at 80% of the fixed budget vs final best",
            "start_epoch": tail_start,
            "budget_epochs": epochs,
            "best_through_start": best_at_tail,
            "best_final": final_best,
            "relative_improvement": tail_relative,
            "passes_1pct": bool(tail_pass),
        },
        "checks": checks,
        "fit_learning_passes": bool(
            checks["train_reduction_at_least_10pct"]
            and checks["validation_reduction_at_least_5pct"]
            and checks["zero_mae_gain_at_least_5pct"]
        ),
        "branch": condition.method,
        "graph_anomaly": {
            "definition": (
                "a graph branch whose final 20% validation MSE still improves by "
                "more than 1% is diagnosed and reported, not retuned"
            ),
            "flagged": bool(condition.uses_graph and not tail_pass),
        },
        "completed_epochs": int(len(history)),
    }


def run_trajectory(
    fit: t007_data.FitData,
    condition: protocol.Condition,
    **kwargs: Any,
) -> FitResult:
    return Trajectory(fit, condition, **kwargs).run()


def finalize_checkpoint(
    fit: t007_data.FitData,
    condition: protocol.Condition,
    *,
    settings: Optional[FitSettings] = None,
    graph: Optional[Any] = None,
    graph_index: Optional[t007_model.NeighborIndex] = None,
    restore: Mapping[str, Any],
) -> FitResult:
    """Rebuild the completed FitResult of a checkpoint without further updates."""
    trajectory = Trajectory(
        fit,
        condition,
        settings=settings,
        graph=graph,
        graph_index=graph_index,
        restore=restore,
    )
    return trajectory._finish()
