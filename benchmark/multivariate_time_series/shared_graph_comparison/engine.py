"""T010 full-window optimization and validation-only epoch selection."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

from benchmark.multivariate_time_series.temporal import model as temporal_model
from benchmark.nograph_baseline.metrics import error_metrics

from . import artifacts, data, model, protocol
from .graph import WeightedNeighborIndex
from .historical import model_state_digest


@dataclass(frozen=True)
class FitSettings:
    purpose: str = "formal"
    device: str = "cuda"
    epochs: int = protocol.EPOCHS
    node_chunk: int = protocol.NODE_CHUNK

    def validate(self):
        if self.purpose not in {"formal", "fixture"}:
            raise protocol.ProtocolError("unsupported fit purpose")
        if self.device not in {"cpu", "cuda"}:
            raise protocol.ProtocolError("unsupported device")
        if not 0 < self.epochs <= protocol.EPOCHS or self.node_chunk <= 0:
            raise protocol.ProtocolError("invalid fit budget or chunk size")
        if self.purpose == "formal":
            protocol.FormalConfig(device=self.device, epochs=self.epochs,
                                  node_chunk=self.node_chunk).validate()
            if not torch.cuda.is_available() or torch.cuda.get_device_name() not in protocol.ALLOWED_FORMAL_GPUS:
                raise protocol.ProtocolError("unsupported formal CUDA device")
        return self


def metrics(prediction, labels):
    if not np.isfinite(prediction).all() or not np.isfinite(labels).all():
        raise protocol.ProtocolError("nonfinite prediction or label")
    result = error_metrics(prediction, labels)
    scores = {key: float(result[key]) for key in ("MAE", "MSE")}
    if not all(math.isfinite(value) for value in scores.values()):
        raise protocol.ProtocolError("nonfinite error metric")
    return scores


def earliest_best(history):
    if not history or any(not math.isfinite(row['validation_MSE']) for row in history):
        raise protocol.ProtocolError("missing or nonfinite validation history")
    return min(history, key=lambda row: (row['validation_MSE'], row['epoch']))


def validate_history(history, updates, epochs):
    if [row['epoch'] for row in history] != list(range(1, epochs + 1)):
        raise protocol.ProtocolError("missing or unordered epochs")
    if len(updates) != epochs * protocol.UPDATES_PER_EPOCH:
        raise protocol.ProtocolError("missing window updates")
    for i, row in enumerate(updates):
        epoch, window = divmod(i, protocol.UPDATES_PER_EPOCH)
        if (row['epoch'], row['window_start'], row['update']) != (epoch + 1, protocol.TRAIN_STARTS[window], i + 1):
            raise protocol.ProtocolError("unordered window updates")
        if not row['finite'] or not all(math.isfinite(row[key]) for key in ('loss_sum', 'pre_clip_norm')):
            raise protocol.ProtocolError("nonfinite window update")
    for row in history:
        if row['updates'] != row['epoch'] * protocol.UPDATES_PER_EPOCH or not all(
            math.isfinite(row[key]) and row[key] >= 0 for key in ('validation_MSE', 'validation_MAE', 'wall_seconds')
        ):
            raise protocol.ProtocolError("invalid epoch record")
    return earliest_best(history)


def diagnostics(initial, selected, history, budget, zero_mae):
    def reduction(before, after):
        return (before - after) / before if before > 0 else None

    train = reduction(initial['train']['MSE'], selected['train']['MSE'])
    val = reduction(initial['validation']['MSE'], selected['validation']['MSE'])
    zero = reduction(zero_mae, selected['validation']['MAE'])
    tail_start = max(1, int(round(budget * .8)))
    tail = [row['validation_MSE'] for row in history if row['epoch'] <= tail_start]
    b320, b400 = min(tail), min(row['validation_MSE'] for row in history)
    improvement = (b320 - b400) / max(1e-12, b320)
    checks = {'train_reduction': train is not None and train >= .10,
              'validation_reduction': val is not None and val >= .05,
              'zero_gain': zero is not None and zero >= .05,
              'tail': improvement <= .01}
    return {'initial': initial, 'selected': selected, 'zero_validation_MAE': zero_mae,
            'reductions': {'train': train, 'validation': val, 'zero': zero},
            'tail': {'start_epoch': tail_start, 'b320': b320, 'b400': b400,
                     'relative_improvement': improvement}, 'checks': checks,
            'graph_anomaly': not all(checks.values()), 'completed_epochs': len(history)}


class Trajectory:
    def __init__(self, fit: data.FitData, condition: protocol.Condition,
                 index: WeightedNeighborIndex, settings: FitSettings,
                 *, check_stop: Callable[[], None] = lambda: None, clock=time.perf_counter):
        self.fit = fit
        self.arrays = fit.arrays
        self.arrays.assert_no_test_labels()
        self.condition = condition.validate()
        self.settings = settings.validate()
        if not np.array_equal(index.node_keys, self.arrays.node_keys):
            raise protocol.ProtocolError("graph and fit keys differ")
        self.index = index
        self.model = model.build_model(seed=condition.model_seed, device=settings.device)
        self.optimizer = model.build_optimizer(self.model)
        self.initial_digest = model_state_digest(self.model.state_dict())
        self.check_stop = check_stop
        self.clock = clock
        self.history = []
        self.updates = []
        self.best = None
        self.latest_prediction = None
        self.initial = None

    def predict(self, inputs):
        return model.predict(self.model, inputs, scale=self.fit.scale,
                             alpha=self.condition.alpha, index=self.index,
                             chunk=self.settings.node_chunk, contexts=self.arrays.node_keys[:, 0],
                             device=self.settings.device, check_stop=self.check_stop)

    def fixed_metrics(self):
        return {'train': metrics(self.predict(self.arrays.train_inputs), self.arrays.train_targets),
                'validation': metrics(self.predict(self.arrays.validation_inputs), self.arrays.validation_targets)}

    def train_epoch(self, epoch):
        self.model.train()
        records = []
        for window, start in enumerate(protocol.TRAIN_STARTS):
            self.check_stop()
            self.optimizer.zero_grad(set_to_none=True)
            loss = model.window_squared_error(self.model, self.arrays.train_inputs[window],
                self.arrays.train_targets[window], scale=self.fit.scale, alpha=self.condition.alpha,
                index=self.index, chunk=self.settings.node_chunk, contexts=self.arrays.node_keys[:, 0],
                denominator=self.arrays.node_count * protocol.HORIZON, device=self.settings.device)
            if not torch.isfinite(loss):
                raise protocol.ProtocolError("nonfinite training loss")
            loss.backward()
            norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                protocol.GRAD_CLIP_NORM, error_if_nonfinite=True))
            self.check_stop()
            self.optimizer.step()
            if not all(torch.isfinite(p).all() for p in self.model.parameters()):
                raise protocol.ProtocolError("nonfinite updated parameters")
            records.append({'epoch': epoch, 'window_start': start, 'window_index': window,
                            'update': (epoch - 1) * protocol.UPDATES_PER_EPOCH + window + 1,
                            'loss_sum': float(loss.detach()), 'pre_clip_norm': norm,
                            'clipped': norm > protocol.GRAD_CLIP_NORM, 'finite': True})
        return records

    def run(self, *, limit_epochs=None, on_checkpoint=None):
        limit = self.settings.epochs if limit_epochs is None else limit_epochs
        if not len(self.history) <= limit <= self.settings.epochs:
            raise protocol.ProtocolError("epoch limit outside budget")
        if self.initial is None:
            self.initial = self.fixed_metrics()
        for epoch in range(len(self.history) + 1, limit + 1):
            begun = self.clock()
            updates = self.train_epoch(epoch)
            prediction = self.predict(self.arrays.validation_inputs)
            val = metrics(prediction, self.arrays.validation_targets)
            if self.best is None or val['MSE'] < self.best['validation']['MSE']:
                self.best = {'epoch': epoch, 'validation': val,
                             'model_state': temporal_model.clone_state_dict(self.model),
                             'prediction': prediction.copy()}
            self.latest_prediction = prediction
            self.updates.extend(updates)
            self.history.append({'epoch': epoch, 'updates': len(self.updates),
                'validation_MSE': val['MSE'], 'validation_MAE': val['MAE'],
                'wall_seconds': self.clock() - begun})
            if on_checkpoint is not None:
                on_checkpoint(self)
        return self

    def selected_diagnostics(self):
        validate_history(self.history, self.updates, len(self.history))
        latest = temporal_model.clone_state_dict(self.model)
        try:
            self.model.load_state_dict(self.best['model_state'])
            selected = self.fixed_metrics()
        finally:
            self.model.load_state_dict(latest)
        zero = float(np.mean(np.abs(self.arrays.validation_targets, dtype=np.float64)))
        return diagnostics(self.initial, selected, self.history, self.settings.epochs, zero)

    def completion_diagnostics(self):
        if len(self.history) != self.settings.epochs:
            raise protocol.ProtocolError("diagnostics require a complete trajectory")
        selected = validate_history(self.history, self.updates, self.settings.epochs)
        if selected['epoch'] != self.best['epoch']:
            raise protocol.ProtocolError("selected epoch differs from history")
        payload = {'condition': self.condition.identity_payload(),
                   'initial_digest': self.initial_digest,
                   'best_epoch': self.best['epoch'],
                   'best_model_digest': model_state_digest(self.best['model_state']),
                   'history': self.history, 'updates': self.updates,
                   'diagnostics': self.selected_diagnostics()}
        return payload

    def save_diagnostics(self, path):
        payload = self.completion_diagnostics()
        artifacts.atomic_write_json(path, payload)
        return payload
