"""T012 trajectory engine: T008 engine plus explicit gaps and per-epoch evidence."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from benchmark.nograph_baseline import metrics as p01_metrics

from .. import data as ev_data
from .. import engine as ev_engine
from .. import graph as ev_graph
from .. import model as ev_model
from .. import protocol as t008_protocol
from . import protocol as ab_protocol


def parameter_digest(model: nn.Module) -> str:
    """Stable SHA-256 over the named float32 parameter bytes (init pairing)."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        arr = tensor.detach().to("cpu").contiguous().numpy()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(arr.shape)).encode("ascii"))
        digest.update(str(arr.dtype).encode("ascii"))
        digest.update(arr.tobytes())
    return digest.hexdigest()


def array_sha256(arr: np.ndarray) -> str:
    data = np.ascontiguousarray(arr)
    inner = hashlib.sha256(data.tobytes()).hexdigest()
    return ab_protocol.content_sha256(
        {"shape": list(data.shape), "dtype": str(data.dtype), "bytes_sha256": inner}
    )


def _aggregate_topk(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    if not records:
        return {"calls": 0}
    sat = [float(r["saturated_fraction"]) for r in records]
    ties = [int(r["cutoff_tie_count"]) for r in records]
    return {
        "calls": int(len(records)),
        "selected_k": int(records[0]["k"]),
        "all_selected_six": bool(all(int(r["k"]) == 6 for r in records)),
        "max_saturated_fraction": float(max(sat)),
        "mean_saturated_fraction": float(sum(sat) / len(sat)),
        "max_cutoff_tie_count": int(max(ties)),
        "last_cutoff_score": float(records[-1]["cutoff_score"]),
        "last_selected_indices_sha256": str(records[-1]["selected_sha256"]),
        "all_finite": bool(all(bool(r["all_finite"]) for r in records)),
    }


def instrument_topk(model: Any) -> None:
    """Wrap ``recurrent._summarize`` to capture the *same* TopK scoring call.

    Only diagnostics are recorded; the original selection and its autograd path
    remain the one actually used by the layer.
    """
    recurrent = model.recurrent
    original = recurrent._summarize
    score_module = getattr(recurrent, "pooling_layer").select

    def wrapped(X: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            score = score_module.act(
                (X * score_module.weight).sum(dim=-1) / score_module.weight.norm(p=2, dim=-1)
            )
            n = int(score.numel())
            k = min(6, n)
            order = torch.argsort(score, descending=True, stable=True)
            selected = order[:k]
            cutoff = float(score[selected[-1]].item()) if k > 0 else float("nan")
            tie_count = int((score == score[selected[-1]]).sum().item()) if k > 0 else 0
            saturated = float((score.abs() >= 0.9999).float().mean().item())
            sel_list = [int(v) for v in selected.detach().to("cpu").tolist()]
            record = {
                "n_nodes": n,
                "k": k,
                "selected_indices": sel_list,
                "selected_sha256": ab_protocol.content_sha256(sel_list),
                "cutoff_score": cutoff,
                "cutoff_tie_count": tie_count,
                "saturated_fraction": saturated,
                "max_abs_score": float(score.abs().max().item()) if n else float("nan"),
                "all_finite": bool(torch.isfinite(score).all().item()),
            }
            scratch = getattr(model, "_t012_topk_scratch", None)
            if scratch is not None:
                scratch.append(record)
        return original(X)

    recurrent._summarize = wrapped
    model._t012_topk_scratch = []


@dataclass
class T012Tier:
    """Minimal tier object accepted by ``T008 FitConfig.validate``."""

    id: str
    epochs: int
    diagnostic_epochs: Tuple[int, ...]
    tail_start_epoch: int
    tail_end_epoch: int
    allowed_learning_rates: Tuple[float, ...]

    @property
    def updates(self) -> int:
        return int(self.epochs) * ab_protocol.UPDATES_PER_EPOCH

    def to_payload(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "epochs": int(self.epochs),
            "diagnostic_epochs": [int(v) for v in self.diagnostic_epochs],
            "tail_start_epoch": int(self.tail_start_epoch),
            "tail_end_epoch": int(self.tail_end_epoch),
        }


def diagnostic_epochs_for(config: ab_protocol.AblationConfig) -> Tuple[int, ...]:
    if config.purpose == "formal":
        return tuple(default_diag := (10, 50, 100, 200, 300, 400, 500))
    values = {int(config.sample_epochs), int(config.tail_start_epoch), int(config.epochs)}
    return tuple(sorted(v for v in values if 1 <= v <= config.epochs))


def tier_for(config: ab_protocol.AblationConfig) -> T012Tier:
    return T012Tier(
        id=f"{config.purpose}-{config.epochs}",
        epochs=int(config.epochs),
        diagnostic_epochs=diagnostic_epochs_for(config),
        tail_start_epoch=int(config.tail_start_epoch),
        tail_end_epoch=int(config.tail_end_epoch),
        allowed_learning_rates=(float(config.learning_rate),),
    )


def build_fit_config(
    config: ab_protocol.AblationConfig, spec: ab_protocol.TrajectorySpec
) -> t008_protocol.FitConfig:
    return t008_protocol.FitConfig(
        model=ab_protocol.MODEL,
        graph_mode=spec.graph_mode,
        shuffle_seed=spec.shuffle_seed,
        seed=int(spec.model_seed),
        learning_rate=float(spec.learning_rate),
        epochs=int(config.epochs),
        grad_clip=float(ab_protocol.GRAD_CLIP_NORM),
        threads=ab_protocol.THREADS,
        device=str(config.device),
        diagnostic_epochs=diagnostic_epochs_for(config),
        allowed_learning_rates=(float(spec.learning_rate),),
    ).validate(tier=tier_for(config))


class T012Trajectory(ev_engine.Trajectory):
    """T008 trajectory with explicit self-loops and T012 per-epoch evidence."""

    def __init__(
        self,
        arrays: ev_data.FitArrays,
        exec_graph: Any,
        config: t008_protocol.FitConfig,
        *,
        hooks: Optional[ev_engine.Hooks] = None,
        restore: Optional[ev_engine.RestoreState] = None,
        tier: Optional[Any] = None,
    ):
        super().__init__(
            arrays,
            exec_graph,
            config,
            hooks=hooks,
            restore=restore,
            tier=tier,
            add_self_loops=False,
        )
        instrument_topk(self.model)
        self.init_digest = parameter_digest(self.model)
        self.init_state = {
            name: tensor.detach().to("cpu").clone()
            for name, tensor in self.model.state_dict().items()
        }
        self._last_validation_prediction: Optional[np.ndarray] = None
        self._last_validation_relu: float = 0.0
        self._last_validation_topk: Dict[str, Any] = {}
        self._best_validation_prediction: Optional[np.ndarray] = None
        self._best_validation_topk: Optional[Dict[str, Any]] = None
        if restart_digest := getattr(restore, "init_digest", None):
            self.init_digest = str(restart_digest)
        if restore is not None:
            best_pred = getattr(restore, "best_validation_prediction", None)
            if best_pred is not None:
                self._best_validation_prediction = np.asarray(best_pred, dtype=np.float64)

    # -- per-epoch instrumentation ---------------------------------------
    def _evaluate_validation(self) -> Dict[str, float]:
        self.model._t012_topk_scratch = []
        val_pred, relu_zero = ev_model.predict_sequence(
            self.model,
            self.arrays.validation_inputs,
            self.edge_index_np,
            self.scale,
            self.config.device,
        )
        metrics = p01_metrics.error_metrics(val_pred, self.arrays.validation_targets)
        self._last_validation_prediction = np.ascontiguousarray(val_pred, dtype=np.float64)
        self._last_validation_relu = float(relu_zero)
        self._last_validation_topk = _aggregate_topk(self.model._t012_topk_scratch)
        return {
            "MSE": float(metrics["MSE"]),
            "MAE": float(metrics["MAE"]),
            "elements": int(metrics["elements"]),
        }

    def _run_one_epoch(self, epoch: int) -> ev_engine.EpochRecord:
        started = float(self.clock())
        if self.hooks.check_stop is not None:
            self.hooks.check_stop()
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        self.model._t012_topk_scratch = []
        pred_scaled, _ = self.model.forward_sequence(self.train_x_scaled, self.edge_index_tensor)
        train_topk = _aggregate_topk(self.model._t012_topk_scratch)
        loss = torch.mean((pred_scaled - self.train_y_scaled) ** 2)
        if not torch.isfinite(loss):
            raise t008_protocol.ProtocolError(f"non-finite training loss at epoch {epoch}")
        loss.backward()
        initial_weight_grad = self.model.recurrent.initial_weight.grad
        initial_grad_norm = (
            float(initial_weight_grad.detach().norm().item())
            if initial_weight_grad is not None
            else 0.0
        )
        total_norm = float(
            nn.utils.clip_grad_norm_(
                self.model.parameters(), max_norm=float(self.config.grad_clip)
            ).item()
        )
        if not np.isfinite(total_norm):
            raise t008_protocol.ProtocolError(f"non-finite gradient norm at epoch {epoch}")
        clipped = 1 if total_norm > float(self.config.grad_clip) else 0
        self.optimizer.step()
        self.updates += 1
        if not all(
            bool(torch.isfinite(parameter).all().item())
            for parameter in self.model.parameters()
        ):
            raise t008_protocol.ProtocolError(f"non-finite parameter at epoch {epoch}")
        self.update_records.append(
            {
                "epoch": int(epoch),
                "update": int(self.updates),
                "window_count": int(self.train_x_scaled.shape[0]),
                "train_loss_scaled": float(loss.detach().item()),
                "pre_clip_norm": total_norm,
                "initial_weight_grad_norm_pre_clip": initial_grad_norm,
                "clipped": bool(clipped),
            }
        )
        if self.hooks.after_update is not None:
            self.hooks.after_update(self, epoch, self.updates)

        val_metrics = self._evaluate_validation()
        if not np.isfinite([val_metrics["MSE"], val_metrics["MAE"]]).all():
            raise t008_protocol.ProtocolError(
                f"non-finite validation metric at epoch {epoch}"
            )
        if not np.isfinite(self._last_validation_prediction).all():
            raise t008_protocol.ProtocolError(
                f"non-finite validation prediction at epoch {epoch}"
            )
        elapsed = max(0.0, float(self.clock()) - started)
        record = ev_engine.EpochRecord(
            epoch=epoch,
            updates=self.updates,
            validation_mse=float(val_metrics["MSE"]),
            validation_mae=float(val_metrics["MAE"]),
            online_train_loss=float(loss.detach().item()),
            clipped_updates=clipped,
            pre_clip_norm_max=total_norm,
            wall_seconds=elapsed,
        )
        payload = record.payload()
        val_pred = self._last_validation_prediction
        payload.update(
            {
                "device": str(self.config.device),
                "topk_saturation": {
                    "train": train_topk,
                    "validation": dict(self._last_validation_topk),
                },
                "validation_prediction_link": {
                    "shape": list(np.asarray(val_pred).shape),
                    "elements": int(np.asarray(val_pred).size),
                    "sha256": array_sha256(val_pred),
                },
                "relu_zero_fraction_validation": float(self._last_validation_relu),
                "initial_weight_grad_norm_pre_clip": initial_grad_norm,
            }
        )
        self.completed_epoch = int(epoch)
        self.epoch_seconds.append(elapsed)
        self.history.append(payload)

        if self.best is None or float(val_metrics["MSE"]) < float(self.best.validation["MSE"]):
            self.best = ev_engine.BestSnapshot(
                epoch=epoch,
                updates=self.updates,
                validation=dict(val_metrics),
                model_state=ev_model.deepcopy_state(self.model.state_dict()),
                optimizer_state=ev_model.deepcopy_state(self.optimizer.state_dict()),
                scale=self.scale,
            )
            self._best_validation_prediction = np.ascontiguousarray(val_pred, dtype=np.float64)
            self._best_validation_topk = dict(self._last_validation_topk)

        if epoch in set(self.config.diagnostic_epochs) or epoch == self.config.epochs:
            diag_map = self.scores.setdefault("diagnostic_epochs", {})
            diag_map[str(epoch)] = self._evaluate_fixed_scores(label=f"epoch_{epoch}")
        return record

    def run(self) -> ev_engine.FitResult:
        result = super().run()
        # ``super().run`` reloads the best state and recomputes validation_prediction.
        if self._best_validation_prediction is None:
            self._best_validation_prediction = np.ascontiguousarray(
                result.validation_prediction, dtype=np.float64
            )
        result.init_digest = self.init_digest  # type: ignore[attr-defined]
        result.init_state = self.init_state  # type: ignore[attr-defined]
        result.best_validation_prediction = self._best_validation_prediction  # type: ignore[attr-defined]
        result.best_validation_topk = self._best_validation_topk  # type: ignore[attr-defined]
        result.latest_validation_prediction = self._last_validation_prediction  # type: ignore[attr-defined]
        return result
