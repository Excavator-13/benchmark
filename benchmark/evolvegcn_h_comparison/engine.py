"""T008 EvolveGCN-H 全序列优化引擎与不可变最佳检查点选择。

协议约束与设计要点：
1. 每轮训练（1 epoch）顺序遍历全部 19 个训练窗（``start = 0..18``），并在每次遍历起始时
   显式将演化权重 ``W`` 重置为 ``None``（即以 ``initial_weight`` 开始演化）。
2. 累积全部 19 个窗口缩放单位 MSE（``mean((pred_w - target_w_scaled)^2)``）并取 19 窗均值，
   执行一次 ``backward()``、全模型梯度范数裁剪 ``max_norm=1.0``、及一次 Adam 更新；
   故总参数更新次数恒等于已完成轮数（``UPDATES_PER_EPOCH = 1``）。
3. 每轮结束后使用固定权重与显式 ``W=None`` 前向评估验证窗（``start=21``），反缩放到
   ``float64`` 原始单位计算 MSE 与 MAE；当且仅当验证 MSE **严格小于** 当前最佳值时更新
   深拷贝最佳快照（平局保留较早轮次，且绝不采用未训练初始化 epoch 0）。
4. 本引擎完全阶段中立：绝不读取测试窗标签，也不直接写入文件；检查点、预算与监控回调
   全部由控制器注入，从而支持可复现的看门狗暂停与父子同条件续训。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch
from torch import nn

from benchmark.nograph_baseline import metrics as p01_metrics

from . import data as ev_data
from . import graph as ev_graph
from . import model as ev_model
from . import protocol

MetricMap = Dict[str, float]


class PauseRequest(RuntimeError):
    """由控制器钩子触发的中断请求，用于安全保存最近完整轮次状态并停止。"""

    def __init__(self, reason: str, detail: Optional[Mapping[str, Any]] = None):
        super().__init__(reason)
        self.reason = reason
        self.detail = dict(detail or {})


@dataclass
class BestSnapshot:
    """按验证集原始单位 MSE 选出的不可变最佳模型与优化器深拷贝。"""

    epoch: int
    updates: int
    validation: MetricMap
    model_state: Dict[str, torch.Tensor]
    optimizer_state: Dict[str, Any]
    scale: float

    def manifest(self) -> Dict[str, Any]:
        return {
            "epoch": int(self.epoch),
            "updates": int(self.updates),
            "validation": dict(self.validation),
            "selection_metric": "validation original-unit MSE",
            "tie_break": "earliest update on an exact tie",
            "initialization_selected": False,
            "scale": float(self.scale),
        }


@dataclass
class EpochRecord:
    epoch: int
    updates: int
    validation_mse: float
    validation_mae: float
    online_train_loss: float
    clipped_updates: int
    pre_clip_norm_max: float
    wall_seconds: float

    def payload(self) -> Dict[str, Any]:
        return {
            "epoch": int(self.epoch),
            "updates": int(self.updates),
            "validation_MSE": float(self.validation_mse),
            "validation_MAE": float(self.validation_mae),
            "online_train_loss_mixed_parameters": float(self.online_train_loss),
            "clipped_updates": int(self.clipped_updates),
            "pre_clip_norm_max": float(self.pre_clip_norm_max),
            "wall_seconds": float(self.wall_seconds),
        }


@dataclass
class Hooks:
    """控制器回调集合。"""

    on_setup_complete: Optional[Callable[["Trajectory"], None]] = None
    on_epoch_complete: Optional[Callable[["Trajectory"], None]] = None
    after_epoch: Optional[Callable[["Trajectory"], None]] = None
    after_update: Optional[Callable[["Trajectory", int, int], None]] = None
    clock: Optional[Callable[[], float]] = None
    check_stop: Optional[Callable[[], None]] = None


@dataclass
class RestoreState:
    """从最近完整轮次恢复点装载的训练轨迹状态。"""

    completed_epoch: int
    updates: int
    model_state: Dict[str, torch.Tensor]
    optimizer_state: Dict[str, Any]
    history: List[Dict[str, Any]]
    scores: Dict[str, Any]
    update_records: List[Dict[str, Any]]
    best: Optional[Dict[str, Any]]
    random_states: Dict[str, Any]


@dataclass
class FitResult:
    status: str
    config: protocol.FitConfig
    scale: float
    history: List[Dict[str, Any]]
    scores: Dict[str, Any]
    best: Dict[str, Any]
    best_model_state: Dict[str, torch.Tensor]
    best_optimizer_state: Dict[str, Any]
    final_model_state: Dict[str, torch.Tensor]
    final_optimizer_state: Dict[str, Any]
    updates: int
    update_records: List[Dict[str, Any]]
    epoch_seconds: List[float]
    validation_prediction: np.ndarray
    validation_targets: np.ndarray
    validation_metrics: MetricMap
    fit_diagnostics: Dict[str, Any]
    parameter_count: int
    parameter_report: Dict[str, Any]
    initial_validation: MetricMap
    cuda_memory: Dict[str, Any]
    pause: Optional[Dict[str, Any]] = None
    completed_epoch: int = 0
    warnings: List[str] = field(default_factory=list)

    @property
    def paused(self) -> bool:
        return self.status != "completed"


class Trajectory:
    """单个固定超参和随机种子的 EvolveGCN-H 训练轨迹状态机。"""

    def __init__(
        self,
        arrays: ev_data.FitArrays,
        exec_graph: ev_graph.ExecutionGraph,
        config: protocol.FitConfig,
        *,
        hooks: Optional[Hooks] = None,
        restore: Optional[RestoreState] = None,
        tier: Optional[Any] = None,
        add_self_loops: bool = True,
    ):
        arrays.assert_no_test_labels()
        if exec_graph.node_count != arrays.node_count:
            raise protocol.ProtocolError(
                f"graph node count {exec_graph.node_count} != demand node count {arrays.node_count}"
            )
        self.arrays = arrays
        self.exec_graph = exec_graph
        self.tier = tier
        self.config = config.validate(tier=tier, expected_graph_mode=exec_graph.graph_mode)
        self.hooks = hooks or Hooks()
        self.clock: Callable[[], float] = self.hooks.clock or time.perf_counter
        self.device = ev_model.resolve_device(self.config.device)

        ev_model.reset_cuda_peak_stats(self.config.device)
        self.add_self_loops = bool(add_self_loops)
        self.model = ev_model.build_model(
            arrays.node_count, self.config, add_self_loops=self.add_self_loops
        )
        self.parameter_report = ev_model.parameter_count_report(self.model)
        if not self.parameter_report["matches_protocol_architecture"]:
            raise protocol.ProtocolError(
                f"EvolveGCNH parameter count is {self.parameter_report['observed']}, "
                f"protocol requires {self.parameter_report['protocol_expected']}"
            )
        self.parameter_count = int(self.parameter_report["observed"])
        self.optimizer = ev_model.build_optimizer(self.model, self.config.learning_rate)
        self.scale = float(
            protocol.normalization_scale(
                float(np.sum(self.arrays.preprocessing_values**2, dtype=np.float64)),
                int(self.arrays.preprocessing_values.size),
            )
        )

        # 预先将图边表、训练集和验证集加载到目标设备（测试集绝不传入本引擎）
        self.edge_index_np = self.exec_graph.edge_index_array()
        self.edge_index_tensor = ev_model.edge_index_tensor(
            self.edge_index_np, self.config.device
        )
        self.train_x_scaled = torch.from_numpy(
            (self.arrays.train_inputs / self.scale).astype(np.float32)
        ).to(device=self.device, dtype=torch.float32)
        self.train_y_scaled = torch.from_numpy(
            (self.arrays.train_targets / self.scale).astype(np.float32)
        ).to(device=self.device, dtype=torch.float32)

        self.history: List[Dict[str, Any]] = []
        self.scores: Dict[str, Any] = {}
        self.best: Optional[BestSnapshot] = None
        self.updates = 0
        self.update_records: List[Dict[str, Any]] = []
        self.epoch_seconds: List[float] = []
        self.warnings: List[str] = []
        self.initial_validation: MetricMap = {}
        self.completed_epoch = 0
        self.pause: Optional[Dict[str, Any]] = None
        if restore is not None:
            self._restore(restore)

    def _restore(self, restore: RestoreState) -> None:
        self.model.load_state_dict(
            {
                name: tensor.to(device=self.device, dtype=torch.float32)
                for name, tensor in restore.model_state.items()
            }
        )
        if restore.optimizer_state:
            self.optimizer.load_state_dict(ev_model.deepcopy_state(restore.optimizer_state))
        ev_model.restore_random_states(restore.random_states, self.config.device)
        self.history = [dict(record) for record in restore.history]
        self.scores = {key: value for key, value in restore.scores.items()}
        self.update_records = [dict(record) for record in restore.update_records]
        self.completed_epoch = int(restore.completed_epoch)
        self.updates = int(restore.updates)
        self.epoch_seconds = [float(record.get("wall_seconds", 0.0)) for record in self.history]
        if restore.best is not None:
            self.best = BestSnapshot(
                epoch=int(restore.best["epoch"]),
                updates=int(restore.best["updates"]),
                validation=dict(restore.best["validation"]),
                model_state=ev_model.deepcopy_state(restore.best["model_state"]),
                optimizer_state=ev_model.deepcopy_state(restore.best["optimizer_state"]),
                scale=float(restore.best["scale"]),
            )
        self.initial_validation = dict(restore.scores.get("init", {}).get("validation", {}))

    def epoch_seconds_map(self) -> Dict[int, float]:
        return {
            int(record["epoch"]): float(record["wall_seconds"])
            for record in self.history
            if record.get("wall_seconds") is not None
        }

    def random_states(self) -> Dict[str, Any]:
        return ev_model.capture_random_states(self.config.device)

    def _evaluate_fixed_scores(self, *, label: str) -> Dict[str, Any]:
        """在当前固定参数下重新完整前向（每次均以 W=None 开始）计算训练与验证原始单位得分。"""
        train_pred, train_zero_frac = ev_model.predict_sequence(
            self.model, self.arrays.train_inputs, self.edge_index_np, self.scale, self.config.device
        )
        val_pred, val_zero_frac = ev_model.predict_sequence(
            self.model, self.arrays.validation_inputs, self.edge_index_np, self.scale, self.config.device
        )
        train_metrics = p01_metrics.error_metrics(train_pred, self.arrays.train_targets)
        val_metrics = p01_metrics.error_metrics(val_pred, self.arrays.validation_targets)
        return {
            "label": label,
            "epoch": int(self.completed_epoch),
            "updates": int(self.updates),
            "fixed_checkpoint_evaluation": True,
            "train": {"MSE": float(train_metrics["MSE"]), "MAE": float(train_metrics["MAE"]), "elements": int(train_metrics["elements"])},
            "validation": {"MSE": float(val_metrics["MSE"]), "MAE": float(val_metrics["MAE"]), "elements": int(val_metrics["elements"])},
            "relu_zero_fraction": {
                "train": float(train_zero_frac),
                "validation": float(val_zero_frac),
            },
        }

    def _evaluate_validation(self) -> MetricMap:
        val_pred, _ = ev_model.predict_sequence(
            self.model, self.arrays.validation_inputs, self.edge_index_np, self.scale, self.config.device
        )
        metrics = p01_metrics.error_metrics(val_pred, self.arrays.validation_targets)
        return {
            "MSE": float(metrics["MSE"]),
            "MAE": float(metrics["MAE"]),
            "elements": int(metrics["elements"]),
        }

    def _run_one_epoch(self, epoch: int) -> EpochRecord:
        started = float(self.clock())
        if self.hooks.check_stop is not None:
            self.hooks.check_stop()
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        # 每个 epoch 从 W=None 起步遍历全部 19 个训练快照
        pred_scaled, _ = self.model.forward_sequence(self.train_x_scaled, self.edge_index_tensor)
        loss = torch.mean((pred_scaled - self.train_y_scaled) ** 2)
        if not torch.isfinite(loss):
            raise protocol.ProtocolError(f"non-finite training loss at epoch {epoch}")
        loss.backward()

        total_norm = float(
            nn.utils.clip_grad_norm_(
                self.model.parameters(), max_norm=float(self.config.grad_clip)
            ).item()
        )
        if not np.isfinite(total_norm):
            raise protocol.ProtocolError(f"non-finite gradient norm at epoch {epoch}")
        clipped = 1 if total_norm > float(self.config.grad_clip) else 0
        self.optimizer.step()
        self.updates += 1

        self.update_records.append(
            {
                "epoch": int(epoch),
                "update": int(self.updates),
                "window_count": int(self.train_x_scaled.shape[0]),
                "train_loss_scaled": float(loss.detach().item()),
                "pre_clip_norm": total_norm,
                "clipped": bool(clipped),
            }
        )
        if self.hooks.after_update is not None:
            self.hooks.after_update(self, epoch, self.updates)

        val_metrics = self._evaluate_validation()
        elapsed = max(0.0, float(self.clock()) - started)
        record = EpochRecord(
            epoch=epoch,
            updates=self.updates,
            validation_mse=float(val_metrics["MSE"]),
            validation_mae=float(val_metrics["MAE"]),
            online_train_loss=float(loss.detach().item()),
            clipped_updates=clipped,
            pre_clip_norm_max=total_norm,
            wall_seconds=elapsed,
        )
        self.completed_epoch = int(epoch)
        self.epoch_seconds.append(elapsed)
        self.history.append(record.payload())

        # 严格小于才更新最佳快照；平局保留较早 epoch
        if self.best is None or float(val_metrics["MSE"]) < float(self.best.validation["MSE"]):
            self.best = BestSnapshot(
                epoch=epoch,
                updates=self.updates,
                validation=dict(val_metrics),
                model_state=ev_model.deepcopy_state(self.model.state_dict()),
                optimizer_state=ev_model.deepcopy_state(self.optimizer.state_dict()),
                scale=self.scale,
            )

        if (
            epoch in set(self.config.diagnostic_epochs)
            or epoch == self.config.epochs
        ):
            diag_map = self.scores.setdefault("diagnostic_epochs", {})
            diag_map[str(epoch)] = self._evaluate_fixed_scores(label=f"epoch_{epoch}")

        return record

    def _fit_diagnostics(
        self, best: BestSnapshot, validation_prediction: np.ndarray
    ) -> Dict[str, Any]:
        scaled_train_inputs = self.arrays.train_inputs / self.scale
        scaled_train_targets = self.arrays.train_targets / self.scale
        scaled_validation_inputs = self.arrays.validation_inputs / self.scale
        scaled_validation_targets = self.arrays.validation_targets / self.scale

        zeroed, _ = ev_model.predict_sequence(
            self.model,
            np.zeros_like(self.arrays.validation_inputs),
            self.edge_index_np,
            self.scale,
            self.config.device,
        )
        _, relu_zero_frac = ev_model.predict_sequence(
            self.model,
            self.arrays.validation_inputs,
            self.edge_index_np,
            self.scale,
            self.config.device,
        )
        baseline = p01_metrics.error_metrics(
            validation_prediction, self.arrays.validation_targets
        )
        zeroed_metrics = p01_metrics.error_metrics(
            zeroed, self.arrays.validation_targets
        )
        return {
            "stage": "fit",
            "test_labels_used": False,
            "graph_mode": self.config.graph_mode,
            "shuffle_seed": self.config.shuffle_seed,
            "quantiles": {
                "train_scaled_inputs": _quantiles(scaled_train_inputs),
                "train_scaled_targets": _quantiles(scaled_train_targets),
                "validation_scaled_inputs": _quantiles(scaled_validation_inputs),
                "validation_scaled_targets": _quantiles(scaled_validation_targets),
                "percentiles": [0, 1, 5, 25, 50, 75, 95, 99, 100],
            },
            "activation_diagnostics": {
                "definition": (
                    "fraction of ReLU output elements equal to zero on validation window; "
                    "top-k node selection inside EvolveGCN-H uses stable=True"
                ),
                "validation_relu_zero_fraction": float(relu_zero_frac),
            },
            "prediction_scale": {
                "validation": _scale_statistics(
                    validation_prediction, self.arrays.validation_targets
                )
            },
            "input_zeroing": {
                "definition": (
                    "validation prediction difference when validation inputs are replaced by zero; "
                    "diagnostic only"
                ),
                "baseline_validation_MAE": float(baseline["MAE"]),
                "zeroed_validation_MAE": float(zeroed_metrics["MAE"]),
                "MAE_change": float(zeroed_metrics["MAE"] - baseline["MAE"]),
                "max_absolute_prediction_change": float(
                    np.max(np.abs(zeroed - validation_prediction))
                ),
            },
            "online_train_loss_note": (
                "history.online_train_loss_mixed_parameters records the scaled batch MSE "
                "prior to that epoch's gradient step and is distinct from fixed-checkpoint training MSE"
            ),
        }

    def run(self) -> FitResult:
        if "init" not in self.scores:
            init_score = self._evaluate_fixed_scores(label="init")
            self.scores["init"] = init_score
            self.initial_validation = dict(init_score["validation"])
        if self.hooks.on_setup_complete is not None:
            self.hooks.on_setup_complete(self)

        start_epoch = self.completed_epoch + 1
        for epoch in range(start_epoch, self.config.epochs + 1):
            try:
                self._run_one_epoch(epoch)
            except PauseRequest as exc:
                self.pause = {
                    "reason": exc.reason,
                    "detail": dict(exc.detail),
                    "completed_epoch": int(self.completed_epoch),
                    "updates": int(self.updates),
                }
                break
            if self.hooks.on_epoch_complete is not None:
                self.hooks.on_epoch_complete(self)
            if self.hooks.after_epoch is not None:
                try:
                    self.hooks.after_epoch(self)
                except PauseRequest as exc:
                    self.pause = {
                        "reason": exc.reason,
                        "detail": dict(exc.detail),
                        "completed_epoch": int(self.completed_epoch),
                        "updates": int(self.updates),
                    }
                    break

        if self.best is None:
            raise protocol.ProtocolError(
                "trajectory stopped before any epoch completed; no best checkpoint exists"
            )
        final_model_state = ev_model.deepcopy_state(self.model.state_dict())
        final_optimizer_state = ev_model.deepcopy_state(self.optimizer.state_dict())

        # 将模型暂时加载到 best 状态以收集固定权重最佳评分、验证预测与诊断统计
        self.model.load_state_dict(
            {
                name: tensor.to(device=self.device, dtype=torch.float32)
                for name, tensor in self.best.model_state.items()
            }
        )
        validation_prediction, _ = ev_model.predict_sequence(
            self.model,
            self.arrays.validation_inputs,
            self.edge_index_np,
            self.scale,
            self.config.device,
        )
        reproduced = p01_metrics.error_metrics(
            validation_prediction, self.arrays.validation_targets
        )
        reproduced_map = {
            "MSE": float(reproduced["MSE"]),
            "MAE": float(reproduced["MAE"]),
            "elements": int(reproduced["elements"]),
        }
        best_score = self._evaluate_fixed_scores(label="best")
        best_score["epoch"] = int(self.best.epoch)
        best_score["updates"] = int(self.best.updates)
        self.scores["best"] = best_score

        diagnostics = self._fit_diagnostics(self.best, validation_prediction)
        cuda_memory = ev_model.cuda_peak_memory_stats(self.config.device)

        if self.completed_epoch < self.config.epochs:
            self.warnings.append(
                f"trajectory stopped at epoch {self.completed_epoch} of {self.config.epochs}"
            )

        return FitResult(
            status="completed" if self.pause is None else "paused",
            config=self.config,
            scale=self.scale,
            history=self.history,
            scores=self.scores,
            best=self.best.manifest(),
            best_model_state=ev_model.deepcopy_state(self.best.model_state),
            best_optimizer_state=ev_model.deepcopy_state(self.best.optimizer_state),
            final_model_state=final_model_state,
            final_optimizer_state=final_optimizer_state,
            updates=int(self.updates),
            update_records=self.update_records,
            epoch_seconds=self.epoch_seconds,
            validation_prediction=validation_prediction,
            validation_targets=np.asarray(self.arrays.validation_targets, dtype=np.float64),
            validation_metrics=reproduced_map,
            fit_diagnostics=diagnostics,
            parameter_count=self.parameter_count,
            parameter_report=self.parameter_report,
            initial_validation=self.initial_validation,
            cuda_memory=cuda_memory,
            pause=self.pause,
            completed_epoch=int(self.completed_epoch),
            warnings=self.warnings,
        )


def _quantiles(values: np.ndarray) -> Dict[str, Any]:
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    if flat.size == 0:
        return {"status": "empty"}
    percentiles = np.percentile(flat, [0, 1, 5, 25, 50, 75, 95, 99, 100])
    return {
        "min": float(percentiles[0]),
        "p1": float(percentiles[1]),
        "p5": float(percentiles[2]),
        "p25": float(percentiles[3]),
        "p50": float(percentiles[4]),
        "p75": float(percentiles[5]),
        "p95": float(percentiles[6]),
        "p99": float(percentiles[7]),
        "max": float(percentiles[8]),
        "mean": float(flat.mean()),
        "std": float(flat.std(ddof=0)),
        "elements": int(flat.size),
    }


def _scale_statistics(prediction: np.ndarray, targets: np.ndarray) -> Dict[str, Any]:
    values = np.asarray(prediction, dtype=np.float64)
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=0)),
        "min": float(values.min()),
        "max": float(values.max()),
        "negative_fraction": float((values < 0).mean()),
        "target_max": float(np.asarray(targets, dtype=np.float64).max()),
    }


def run_trajectory(
    arrays: ev_data.FitArrays,
    exec_graph: ev_graph.ExecutionGraph,
    config: protocol.FitConfig,
    *,
    hooks: Optional[Hooks] = None,
    restore: Optional[RestoreState] = None,
    tier: Optional[Any] = None,
    add_self_loops: bool = True,
) -> FitResult:
    return Trajectory(
        arrays,
        exec_graph,
        config,
        hooks=hooks,
        restore=restore,
        tier=tier,
        add_self_loops=add_self_loops,
    ).run()
