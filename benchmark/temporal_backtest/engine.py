"""P02-T013 三模型统一训练引擎、确定性恢复、诊断采集与折内选模。

复用既有基础组件但不改动任何旧包：
- GRU / LSTM：复用 ``benchmark.multivariate_time_series.temporal.model.RecurrentForecaster``
  与 ``benchmark.multivariate_time_series.temporal.engine.squared_error_sum``；
- EvolveGCN-H 仅自环：复用 ``benchmark.evolvegcn_h_comparison.model.EvolveGCNHForecaster``
  （显式 ``add_self_loops=False, cached=False`` 并传入精确 N 条单位阵自环边）。
"""

from __future__ import annotations

import copy
import hashlib
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from benchmark.evolvegcn_h_comparison import model as ev_model
from benchmark.multivariate_time_series.temporal import engine as t006_engine
from benchmark.multivariate_time_series.temporal import model as t006_model
from benchmark.nograph_baseline import metrics as p01_metrics
from benchmark.nograph_baseline import protocol as p01

from . import data as t013_data
from . import matrix, protocol


def resolve_device(device: str) -> torch.device:
    protocol.validate_device(device)
    if device == "cuda":
        if not torch.cuda.is_available():
            raise protocol.T013Error("CUDA execution requested, but torch.cuda.is_available() is False")
        return torch.device("cuda", 0)
    return torch.device("cpu")


def set_determinism(seed: int, threads: int = 1, device: str = "cpu") -> None:
    """配置全链路 CPU/CUDA 确定性、FP32 与关闭 AMP/TF32。"""
    if int(threads) != 1:
        raise protocol.T013Error(f"threads must be 1, got {threads}")
    resolved = resolve_device(device)
    if resolved.type == "cuda":
        cfg = os.environ.get("CUBLAS_WORKSPACE_CONFIG", "")
        if cfg not in {":4096:8", ":16:8"}:
            if torch.cuda.is_initialized():
                raise protocol.T013Error(
                    "CUDA is already initialized without CUBLAS_WORKSPACE_CONFIG=:4096:8 or :16:8"
                )
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(1)
    try:
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
    except RuntimeError:  # pragma: no cover - already initialized
        pass
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if resolved.type == "cuda":
        torch.cuda.init()
        torch.cuda.manual_seed_all(int(seed))
    torch.use_deterministic_algorithms(True)


def parameter_digest(model: nn.Module) -> str:
    """基于命名 float32 参数字节计算初始参数摘要。"""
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
    return protocol.content_sha256(
        {"shape": list(data.shape), "dtype": str(data.dtype), "bytes_sha256": inner}
    )


def parameter_count(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def trainable_parameter_count(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def deepcopy_state(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().to("cpu").clone()
    if isinstance(value, Mapping):
        return {k: deepcopy_state(v) for k, v in value.items()}
    if isinstance(value, list):
        return [deepcopy_state(v) for v in value]
    if isinstance(value, tuple):
        return tuple(deepcopy_state(v) for v in value)
    return copy.deepcopy(value)


def clone_model_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {
        name: tensor.detach().to(device="cpu", dtype=torch.float32).clone()
        for name, tensor in model.state_dict().items()
    }


def capture_random_states(device: str) -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().clone(),
    }
    if resolve_device(device).type == "cuda":
        state["torch_cuda_all"] = [t.cpu().clone() for t in torch.cuda.get_rng_state_all()]
    else:
        state["torch_cuda_all"] = None
    return state


def restore_random_states(states: Mapping[str, Any], device: str) -> None:
    if states.get("python") is not None:
        random.setstate(states["python"])
    if states.get("numpy") is not None:
        np.random.set_state(states["numpy"])
    if states.get("torch_cpu") is not None:
        torch.set_rng_state(states["torch_cpu"].to("cpu", dtype=torch.uint8))
    if resolve_device(device).type == "cuda" and states.get("torch_cuda_all") is not None:
        torch.cuda.set_rng_state_all(
            [t.to("cpu", dtype=torch.uint8) for t in states["torch_cuda_all"]]
        )


def explicit_unit_self_loops_np(num_nodes: int) -> np.ndarray:
    """构建精确 ``N`` 条单位阵自环边 ``[2, N]``（零非自环边）。"""
    n = int(num_nodes)
    if n < 6:
        raise protocol.T013Error(f"EvolveGCN-H requires at least 6 nodes, got {n}")
    idx = np.arange(n, dtype=np.int64)
    return np.ascontiguousarray(np.stack([idx, idx], axis=0), dtype=np.int64)


def _instrument_topk(model: Any) -> None:
    """无侵入包裹 ``EvolveGCNH._summarize`` 记录每步 TopK 选择与饱和度。"""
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
                "selected_sha256": protocol.content_sha256(sel_list),
                "cutoff_score": cutoff,
                "cutoff_tie_count": tie_count,
                "saturated_fraction": saturated,
                "max_abs_score": float(score.abs().max().item()) if n else float("nan"),
                "all_finite": bool(torch.isfinite(score).all().item()),
            }
            scratch = getattr(model, "_t013_topk_scratch", None)
            if scratch is not None:
                scratch.append(record)
        return original(X)

    recurrent._summarize = wrapped
    model._t013_topk_scratch = []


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


def build_model(
    model_name: str,
    *,
    num_nodes: int,
    seed: int,
    device: str = "cpu",
) -> nn.Module:
    """在指定 seed 与设备上确定性构建 T013 协议指定架构，并硬性校验参数量。"""
    protocol.validate_model(model_name)
    set_determinism(seed=int(seed), threads=protocol.THREADS, device=device)
    target = resolve_device(device)
    expected_params = int(protocol.MODEL_SPECS[model_name]["param_count"])

    if model_name in ("GRU", "LSTM"):
        spec = protocol.MODEL_SPECS[model_name]
        net: nn.Module = t006_model.RecurrentForecaster(
            model_name,
            hidden_size=int(spec["hidden_size"]),
            layers=int(spec["layers"]),
        ).to(device=target, dtype=torch.float32)
    else:
        net = ev_model.EvolveGCNHForecaster(
            num_nodes=int(num_nodes),
            window_size=p01.INPUT_LENGTH,
            pred_length=p01.HORIZON,
            add_self_loops=False,
            cached=False,
        ).to(device=target, dtype=torch.float32)
        if net.add_self_loops or net.cached:
            raise protocol.T013Error(
                "EvolveGCNH self-only must disable add_self_loops and adjacency caching"
            )
        _instrument_topk(net)

    observed = trainable_parameter_count(net)
    if observed != expected_params:
        raise protocol.T013Error(
            f"{model_name} parameter count mismatch: observed {observed} != expected {expected_params}"
        )
    return net


def build_optimizer(model: nn.Module, learning_rate: float) -> torch.optim.Adam:
    return torch.optim.Adam(
        model.parameters(),
        lr=float(learning_rate),
        betas=protocol.ADAM_BETAS,
        eps=protocol.ADAM_EPS,
        weight_decay=protocol.WEIGHT_DECAY,
        amsgrad=protocol.AMSGRAD,
    )


def predict_recurrent(
    model: t006_model.RecurrentForecaster,
    inputs: np.ndarray,
    scale: float,
    node_chunk: int,
    *,
    device: str = "cpu",
    collect_hidden_stats: bool = False,
) -> Tuple[np.ndarray, Optional[float]]:
    """无副作用的 GRU/LSTM 推理；LSTM 仅使用输出隐状态 h，绝不使用 c_n。"""
    values = np.asarray(inputs, dtype=np.float64)
    if values.ndim != 3 or values.shape[2] != p01.INPUT_LENGTH:
        raise protocol.T013Error(f"inputs must be [windows, nodes, 6], got {values.shape}")
    if int(node_chunk) <= 0:
        raise protocol.T013Error("node_chunk must be positive")
    windows, nodes, _ = values.shape
    scaled = (values / float(scale)).astype(np.float32)
    result = np.empty((windows, nodes, p01.HORIZON), dtype=np.float64)
    saturated = 0
    hidden_elements = 0
    was_training = model.training
    model.eval()
    target = resolve_device(device)
    try:
        with torch.no_grad():
            for window in range(windows):
                for begin in range(0, nodes, int(node_chunk)):
                    end = min(nodes, begin + int(node_chunk))
                    tensor = torch.from_numpy(scaled[window, begin:end]).unsqueeze(-1).to(target)
                    pred = model(tensor) * float(scale)
                    result[window, begin:end] = pred.to("cpu", dtype=torch.float64).numpy()
                    if collect_hidden_stats:
                        hidden = model.hidden_sequence(tensor)
                        saturated += int((hidden.abs() > 0.99).sum().item())
                        hidden_elements += int(hidden.numel())
    finally:
        model.train(was_training)
    fraction = (saturated / hidden_elements) if hidden_elements else None
    return np.ascontiguousarray(result, dtype=np.float64), fraction


def predict_evolvegcn(
    model: ev_model.EvolveGCNHForecaster,
    inputs: np.ndarray,
    edge_index_np: np.ndarray,
    scale: float,
    *,
    device: str = "cpu",
) -> Tuple[np.ndarray, float, Dict[str, Any]]:
    """显式从 ``W=None`` 冷启动前向评估 EvolveGCN-H 仅自环并收集 TopK 诊断。"""
    model._t013_topk_scratch = []
    pred_orig, relu_zero_frac = ev_model.predict_sequence(
        model, inputs, edge_index_np, scale, device
    )
    topk_stats = _aggregate_topk(model._t013_topk_scratch)
    return np.ascontiguousarray(pred_orig, dtype=np.float64), float(relu_zero_frac), topk_stats


def predict_model(
    model_name: str,
    model: nn.Module,
    inputs: np.ndarray,
    scale: float,
    *,
    node_chunk: int = protocol.DEFAULT_NODE_CHUNK,
    device: str = "cpu",
) -> np.ndarray:
    """统一模型推理入口（供报告阶段解码后评估 validation 与 eval 使用）。"""
    if model_name in ("GRU", "LSTM"):
        pred, _ = predict_recurrent(
            model,  # type: ignore[arg-type]
            inputs,
            scale,
            node_chunk,
            device=device,
        )
        return pred
    edge_index = explicit_unit_self_loops_np(inputs.shape[1])
    pred, _, _ = predict_evolvegcn(
        model,  # type: ignore[arg-type]
        inputs,
        edge_index,
        scale,
        device=device,
    )
    return pred


@dataclass
class BestSnapshot:
    epoch: int
    updates: int
    validation: Dict[str, float]
    model_state: Dict[str, torch.Tensor]
    optimizer_state: Dict[str, Any]
    validation_prediction: np.ndarray
    scale: float
    topk: Optional[Dict[str, Any]] = None

    def manifest(self) -> Dict[str, Any]:
        return {
            "epoch": int(self.epoch),
            "updates": int(self.updates),
            "validation": dict(self.validation),
            "selection_metric": "validation original-unit MSE",
            "tie_break": "earliest epoch >= 1 on exact tie",
            "initialization_selected": False,
            "scale": float(self.scale),
            "validation_prediction_sha256": array_sha256(self.validation_prediction),
        }


@dataclass
class RestoreState:
    scientific_identity: Dict[str, Any]
    completed_epoch: int
    updates: int
    model_state: Dict[str, torch.Tensor]
    optimizer_state: Dict[str, Any]
    history: List[Dict[str, Any]]
    scores: Dict[str, Any]
    update_records: List[Dict[str, Any]]
    best: Dict[str, Any]
    random_states: Dict[str, Any]
    init_digest: str
    init_state: Dict[str, torch.Tensor]
    best_validation_topk: Optional[Dict[str, Any]] = None


@dataclass
class FitResult:
    status: str  # "completed" | "sampled" | "paused"
    spec: matrix.TrajectorySpec
    learning_rate: float
    scale: float
    parameter_count: int
    init_digest: str
    init_state: Dict[str, torch.Tensor]
    completed_epoch: int
    updates: int
    history: List[Dict[str, Any]]
    scores: Dict[str, Any]
    update_records: List[Dict[str, Any]]
    epoch_seconds: List[float]
    best: Dict[str, Any]
    best_model_state: Dict[str, torch.Tensor]
    best_optimizer_state: Dict[str, Any]
    final_model_state: Dict[str, torch.Tensor]
    final_optimizer_state: Dict[str, Any]
    best_validation_prediction: np.ndarray
    latest_validation_prediction: np.ndarray
    validation_targets: np.ndarray
    validation_metrics: Dict[str, float]
    fit_diagnostics: Dict[str, Any]
    scientific_identity: Dict[str, Any]
    random_states: Dict[str, Any]
    best_validation_topk: Optional[Dict[str, Any]] = None
    warnings: List[str] = field(default_factory=list)


def scientific_identity_payload(
    *,
    config: protocol.BacktestConfig,
    spec: matrix.TrajectorySpec,
    learning_rate: float,
    bundle: t013_data.FoldFitBundle,
) -> Dict[str, Any]:
    """路径无关的科学计算身份（用于断点恢复与重复配对校验）。"""
    return {
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "protocol_identity_sha256": protocol.protocol_identity_sha256(),
        "fold": spec.fold,
        "model": spec.model,
        "model_seed": int(spec.model_seed),
        "learning_rate": float(learning_rate),
        "epochs": int(spec.epochs),
        "hidden_size": (
            int(protocol.MODEL_SPECS[spec.model]["hidden_size"])
            if spec.model in ("GRU", "LSTM")
            else None
        ),
        "layers": (
            int(protocol.MODEL_SPECS[spec.model]["layers"])
            if spec.model in ("GRU", "LSTM")
            else None
        ),
        "node_chunk": int(config.node_chunk),
        "grad_clip": float(protocol.GRAD_CLIP_NORM),
        "device": str(config.device),
        "threads": protocol.THREADS,
        "dataset": protocol.DATASET,
        "mode": protocol.MODE,
        "nodes": int(bundle.node_count),
        "node_keys_sha256": bundle.node_keys_sha256,
        "source_sha256": bundle.source_sha256,
        "scale": float(bundle.scale),
        "train_starts": list(bundle.train_starts),
        "validation_starts": list(bundle.validation_starts),
    }


def _check_finite_array(arr: np.ndarray, label: str) -> None:
    if not np.isfinite(arr).all():
        raise protocol.T013Error(f"non-finite values in {label}")


def _check_finite_model(model: nn.Module, label: str) -> None:
    for name, param in model.named_parameters():
        if not bool(torch.isfinite(param).all().item()):
            raise protocol.T013Error(f"non-finite parameter {name} at {label}")


def _quantiles(values: np.ndarray) -> Dict[str, Any]:
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    if flat.size == 0:
        return {"status": "empty"}
    pcts = np.percentile(flat, [0, 1, 5, 25, 50, 75, 95, 99, 100])
    return {
        "min": float(pcts[0]),
        "p1": float(pcts[1]),
        "p5": float(pcts[2]),
        "p25": float(pcts[3]),
        "p50": float(pcts[4]),
        "p75": float(pcts[5]),
        "p95": float(pcts[6]),
        "p99": float(pcts[7]),
        "max": float(pcts[8]),
        "mean": float(flat.mean()),
        "std": float(flat.std(ddof=0)),
        "elements": int(flat.size),
    }


class TrajectoryRunner:
    """Fold A/B 单个确定性轨迹的训练、验证与检查点维护机。"""

    def __init__(
        self,
        bundle: t013_data.FoldFitBundle,
        config: protocol.BacktestConfig,
        spec: matrix.TrajectorySpec,
        *,
        learning_rate: float,
        restore: Optional[RestoreState] = None,
        on_epoch_complete: Optional[Callable[["TrajectoryRunner"], None]] = None,
        clock: Optional[Callable[[], float]] = None,
    ):
        bundle.assert_no_eval_or_test_labels()
        if spec.fold != bundle.fold:
            raise protocol.T013Error(f"spec fold {spec.fold} != bundle fold {bundle.fold}")
        self.bundle = bundle
        self.config = config
        self.spec = spec
        self.learning_rate = float(learning_rate)
        self.on_epoch_complete = on_epoch_complete
        self.clock = clock or time.perf_counter
        self.device = resolve_device(config.device)
        self.scale = float(bundle.scale)

        self.scientific_identity = scientific_identity_payload(
            config=config,
            spec=spec,
            learning_rate=self.learning_rate,
            bundle=bundle,
        )
        self.model = build_model(
            spec.model,
            num_nodes=bundle.node_count,
            seed=spec.model_seed,
            device=config.device,
        )
        self.parameter_count = trainable_parameter_count(self.model)
        self.optimizer = build_optimizer(self.model, self.learning_rate)

        self.init_digest = parameter_digest(self.model)
        self.init_state = clone_model_state(self.model)

        self.edge_index_np: Optional[np.ndarray] = None
        self.edge_index_tensor: Optional[torch.Tensor] = None
        self.train_x_scaled: Optional[torch.Tensor] = None
        self.train_y_scaled: Optional[torch.Tensor] = None
        if spec.model == "EvolveGCNH":
            self.edge_index_np = explicit_unit_self_loops_np(bundle.node_count)
            self.edge_index_tensor = torch.from_numpy(self.edge_index_np).to(
                device=self.device, dtype=torch.long
            )
            self.train_x_scaled = torch.from_numpy(
                (bundle.train_inputs / self.scale).astype(np.float32)
            ).to(device=self.device, dtype=torch.float32)
            self.train_y_scaled = torch.from_numpy(
                (bundle.train_targets / self.scale).astype(np.float32)
            ).to(device=self.device, dtype=torch.float32)

        self.completed_epoch = 0
        self.updates = 0
        self.history: List[Dict[str, Any]] = []
        self.scores: Dict[str, Any] = {}
        self.update_records: List[Dict[str, Any]] = []
        self.epoch_seconds: List[float] = []
        self.best: Optional[BestSnapshot] = None
        self._last_validation_prediction: Optional[np.ndarray] = None
        self._last_validation_topk: Optional[Dict[str, Any]] = None
        self._last_validation_relu: Optional[float] = None
        self._last_validation_hidden_sat: Optional[float] = None
        self.warnings: List[str] = []

        if restore is not None:
            self._restore(restore)

    def _restore(self, restore: RestoreState) -> None:
        protocol.reject_main_split_artifact(restore.scientific_identity, label="restore.scientific_identity")
        if restore.scientific_identity != self.scientific_identity:
            raise protocol.T013Error(
                "checkpoint scientific_identity mismatch; refusing cross-condition or cross-fold resume"
            )
        if restore.init_digest != self.init_digest:
            raise protocol.T013Error(
                f"checkpoint init_digest {restore.init_digest} != freshly initialized {self.init_digest}"
            )
        self.model.load_state_dict(
            {
                name: tensor.to(device=self.device, dtype=torch.float32)
                for name, tensor in restore.model_state.items()
            }
        )
        self.optimizer.load_state_dict(deepcopy_state(restore.optimizer_state))
        restore_random_states(restore.random_states, self.config.device)
        self.completed_epoch = int(restore.completed_epoch)
        self.updates = int(restore.updates)
        self.history = [dict(r) for r in restore.history]
        self.scores = copy.deepcopy(dict(restore.scores))
        self.update_records = [dict(r) for r in restore.update_records]
        self.epoch_seconds = [float(r.get("wall_seconds", 0.0)) for r in self.history]
        if restore.best is not None:
            self.best = BestSnapshot(
                epoch=int(restore.best["epoch"]),
                updates=int(restore.best["updates"]),
                validation=dict(restore.best["validation"]),
                model_state=deepcopy_state(restore.best["model_state"]),
                optimizer_state=deepcopy_state(restore.best["optimizer_state"]),
                validation_prediction=np.ascontiguousarray(
                    restore.best["validation_prediction"], dtype=np.float64
                ),
                scale=float(restore.best["scale"]),
                topk=deepcopy_state(restore.best.get("topk")),
            )

    def build_recovery_payload(self) -> Dict[str, Any]:
        """构建轮边界原子断点恢复载荷（支持路径无关续跑）。"""
        return {
            "scientific_version": protocol.SCIENTIFIC_VERSION,
            "scientific_identity": dict(self.scientific_identity),
            "trajectory_id": self.spec.trajectory_id,
            "completed_epoch": int(self.completed_epoch),
            "updates": int(self.updates),
            "model_state": clone_model_state(self.model),
            "optimizer_state": deepcopy_state(self.optimizer.state_dict()),
            "random_states": capture_random_states(self.config.device),
            "history": [dict(r) for r in self.history],
            "scores": copy.deepcopy(self.scores),
            "update_records": [dict(r) for r in self.update_records],
            "init_digest": self.init_digest,
            "init_state": deepcopy_state(self.init_state),
            "best": (
                {
                    "epoch": int(self.best.epoch),
                    "updates": int(self.best.updates),
                    "validation": dict(self.best.validation),
                    "model_state": deepcopy_state(self.best.model_state),
                    "optimizer_state": deepcopy_state(self.best.optimizer_state),
                    "validation_prediction": np.ascontiguousarray(
                        self.best.validation_prediction, dtype=np.float64
                    ),
                    "scale": float(self.best.scale),
                    "topk": deepcopy_state(self.best.topk),
                }
                if self.best is not None
                else None
            ),
        }

    def _evaluate_split_arrays(self, inputs: np.ndarray, targets: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        if self.spec.model in ("GRU", "LSTM"):
            pred, sat = predict_recurrent(
                self.model,  # type: ignore[arg-type]
                inputs,
                self.scale,
                self.config.node_chunk,
                device=self.config.device,
                collect_hidden_stats=True,
            )
            self._last_validation_hidden_sat = sat
        else:
            assert self.edge_index_np is not None
            pred, relu_zero, topk_stats = predict_evolvegcn(
                self.model,  # type: ignore[arg-type]
                inputs,
                self.edge_index_np,
                self.scale,
                device=self.config.device,
            )
            self._last_validation_relu = relu_zero
            self._last_validation_topk = topk_stats
        _check_finite_array(pred, "prediction")
        rec = p01_metrics.error_metrics(pred, targets)
        mse = float(rec["MSE"])
        mae = float(rec["MAE"])
        if not (np.isfinite(mse) and np.isfinite(mae)):
            raise protocol.T013Error("non-finite evaluation MSE/MAE")
        return pred, {"MSE": mse, "MAE": mae, "RMSE": float(rec["RMSE"]), "elements": int(rec["elements"])}

    def _evaluate_fixed_scores(self) -> Dict[str, Any]:
        # EvolveGCN-H train 前向和 validation 前向均严格冷启动 W=None
        train_pred, train_metrics = self._evaluate_split_arrays(
            self.bundle.train_inputs, self.bundle.train_targets
        )
        del train_pred
        val_pred, val_metrics = self._evaluate_split_arrays(
            self.bundle.validation_inputs, self.bundle.validation_targets
        )
        self._last_validation_prediction = val_pred
        return {
            "train": {"MSE": float(train_metrics["MSE"]), "MAE": float(train_metrics["MAE"])},
            "validation": {"MSE": float(val_metrics["MSE"]), "MAE": float(val_metrics["MAE"])},
            "parameter_state": "fixed",
        }

    def _train_epoch_recurrent(self, epoch: int) -> Dict[str, Any]:
        self.model.train()
        denominator = int(self.bundle.node_count * p01.HORIZON)
        loss_total = 0.0
        clipped_count = 0
        pre_clip_max = 0.0
        contexts = self.bundle.node_keys[:, 0]
        for window, start in enumerate(self.bundle.train_starts):
            self.optimizer.zero_grad(set_to_none=True)
            loss_tensor = t006_engine.squared_error_sum(
                self.model,
                self.bundle.train_inputs[window],
                self.bundle.train_targets[window],
                self.scale,
                self.config.node_chunk,
                denominator,
                contexts=contexts,
                check_stop=None,
                device=self.config.device,
            )
            if not bool(torch.isfinite(loss_tensor).all().item()):
                raise protocol.T013Error(f"non-finite training loss at epoch {epoch} window {start}")
            loss_tensor.backward()
            pre_clip = float(
                nn.utils.clip_grad_norm_(self.model.parameters(), float(protocol.GRAD_CLIP_NORM))
            )
            if not np.isfinite(pre_clip):
                raise protocol.T013Error(f"non-finite gradient norm at epoch {epoch} window {start}")
            pre_clip_max = max(pre_clip_max, pre_clip)
            was_clipped = pre_clip > float(protocol.GRAD_CLIP_NORM)
            clipped_count += int(was_clipped)
            self.optimizer.step()
            _check_finite_model(self.model, f"epoch {epoch} window {start}")
            self.updates += 1
            loss_val = float(loss_tensor.detach().item())
            loss_total += loss_val
            self.update_records.append(
                {
                    "epoch": int(epoch),
                    "update": int(self.updates),
                    "window_index": int(window),
                    "window_start": int(start),
                    "train_loss_scaled": loss_val,
                    "pre_clip_norm": pre_clip,
                    "clipped": bool(was_clipped),
                }
            )
        return {
            "online_train_loss": float(loss_total),
            "clipped_updates": int(clipped_count),
            "pre_clip_norm_max": float(pre_clip_max),
            "extra_history": {},
        }

    def _train_epoch_evolvegcn(self, epoch: int) -> Dict[str, Any]:
        assert self.train_x_scaled is not None and self.train_y_scaled is not None
        assert self.edge_index_tensor is not None
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        self.model._t013_topk_scratch = []
        pred_scaled, _ = self.model.forward_sequence(self.train_x_scaled, self.edge_index_tensor)  # type: ignore[operator]
        train_topk = _aggregate_topk(self.model._t013_topk_scratch)
        loss = torch.mean((pred_scaled - self.train_y_scaled) ** 2)
        if not bool(torch.isfinite(loss).all().item()):
            raise protocol.T013Error(f"non-finite training loss at epoch {epoch}")
        loss.backward()
        init_w_grad = self.model.recurrent.initial_weight.grad  # type: ignore[union-attr]
        init_grad_norm = (
            float(init_w_grad.detach().norm().item()) if init_w_grad is not None else 0.0
        )
        total_norm = float(
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=float(protocol.GRAD_CLIP_NORM)).item()
        )
        if not np.isfinite(total_norm) or not np.isfinite(init_grad_norm):
            raise protocol.T013Error(f"non-finite gradient norm at epoch {epoch}")
        clipped = 1 if total_norm > float(protocol.GRAD_CLIP_NORM) else 0
        self.optimizer.step()
        _check_finite_model(self.model, f"epoch {epoch}")
        self.updates += 1
        loss_val = float(loss.detach().item())
        self.update_records.append(
            {
                "epoch": int(epoch),
                "update": int(self.updates),
                "window_count": int(self.train_x_scaled.shape[0]),
                "train_loss_scaled": loss_val,
                "pre_clip_norm": total_norm,
                "initial_weight_grad_norm_pre_clip": init_grad_norm,
                "clipped": bool(clipped),
            }
        )
        return {
            "online_train_loss": loss_val,
            "clipped_updates": int(clipped),
            "pre_clip_norm_max": float(total_norm),
            "extra_history": {
                "initial_weight_grad_norm_pre_clip": init_grad_norm,
                "train_topk_saturation": train_topk,
            },
        }

    def run(self, *, max_epoch: Optional[int] = None) -> FitResult:
        target_end = int(self.spec.epochs if max_epoch is None else min(max_epoch, self.spec.epochs))
        if target_end < self.completed_epoch:
            raise protocol.T013Error(
                f"target_end {target_end} < already completed_epoch {self.completed_epoch}"
            )
        if self.completed_epoch == 0:
            init_scores = self._evaluate_fixed_scores()
            init_scores["epoch"] = 0
            init_scores["updates"] = 0
            init_scores["selectable"] = False
            init_scores["note"] = "epoch 0 initialization diagnostic only; never selectable"
            self.scores["init"] = init_scores

        for epoch in range(self.completed_epoch + 1, target_end + 1):
            started = float(self.clock())
            if self.spec.model in ("GRU", "LSTM"):
                train_info = self._train_epoch_recurrent(epoch)
            else:
                train_info = self._train_epoch_evolvegcn(epoch)

            val_pred, val_metrics = self._evaluate_split_arrays(
                self.bundle.validation_inputs, self.bundle.validation_targets
            )
            self._last_validation_prediction = val_pred

            # 严格 '<' 保证精确平局保留最早 epoch (>= 1)
            if self.best is None or float(val_metrics["MSE"]) < float(self.best.validation["MSE"]):
                self.best = BestSnapshot(
                    epoch=int(epoch),
                    updates=int(self.updates),
                    validation={"MSE": float(val_metrics["MSE"]), "MAE": float(val_metrics["MAE"]), "RMSE": float(val_metrics["RMSE"])},
                    model_state=clone_model_state(self.model),
                    optimizer_state=deepcopy_state(self.optimizer.state_dict()),
                    validation_prediction=np.ascontiguousarray(val_pred, dtype=np.float64),
                    scale=self.scale,
                    topk=deepcopy_state(self._last_validation_topk),
                )

            elapsed = max(0.0, float(self.clock()) - started)
            record: Dict[str, Any] = {
                "epoch": int(epoch),
                "updates": int(self.updates),
                "validation_MSE": float(val_metrics["MSE"]),
                "validation_MAE": float(val_metrics["MAE"]),
                "validation_RMSE": float(val_metrics["RMSE"]),
                "online_train_loss_mixed_parameters": float(train_info["online_train_loss"]),
                "clipped_updates": int(train_info["clipped_updates"]),
                "pre_clip_norm_max": float(train_info["pre_clip_norm_max"]),
                "wall_seconds": float(elapsed),
                "device": str(self.config.device),
                "validation_prediction_link": {
                    "shape": list(val_pred.shape),
                    "elements": int(val_pred.size),
                    "sha256": array_sha256(val_pred),
                },
            }
            if self.spec.model in ("GRU", "LSTM"):
                record["hidden_saturation_fraction"] = self._last_validation_hidden_sat
            else:
                record["topk_saturation"] = {
                    "train": train_info["extra_history"]["train_topk_saturation"],
                    "validation": dict(self._last_validation_topk or {}),
                }
                record["relu_zero_fraction_validation"] = self._last_validation_relu
                record["initial_weight_grad_norm_pre_clip"] = train_info["extra_history"][
                    "initial_weight_grad_norm_pre_clip"
                ]

            self.completed_epoch = int(epoch)
            self.history.append(record)
            self.epoch_seconds.append(float(elapsed))

            if epoch in self.spec.diagnostic_epochs or epoch == self.spec.epochs:
                diag_scores = self._evaluate_fixed_scores()
                diag_scores["epoch"] = int(epoch)
                diag_scores["updates"] = int(self.updates)
                self.scores.setdefault("diagnostic_epochs", {})[str(epoch)] = diag_scores

            if self.on_epoch_complete is not None:
                self.on_epoch_complete(self)
                # 含检查点落盘的整轮总时长更新
                total_elapsed = max(0.0, float(self.clock()) - started)
                self.history[-1]["wall_seconds"] = total_elapsed
                self.epoch_seconds[-1] = total_elapsed

        return self._finish(sampled_stop=(target_end < self.spec.epochs))

    def _finish(self, *, sampled_stop: bool) -> FitResult:
        if self.best is None:
            raise protocol.T013Error("no selectable validation checkpoint (epoch >= 1) was recorded")
        final_model_state = clone_model_state(self.model)
        final_optimizer_state = deepcopy_state(self.optimizer.state_dict())
        latest_val_pred = (
            np.ascontiguousarray(self._last_validation_prediction, dtype=np.float64)
            if self._last_validation_prediction is not None
            else np.ascontiguousarray(self.best.validation_prediction, dtype=np.float64)
        )

        # 加载最佳权重复评固定参数训练集与验证集
        self.model.load_state_dict(
            {k: v.to(device=self.device, dtype=torch.float32) for k, v in self.best.model_state.items()}
        )
        best_fixed = self._evaluate_fixed_scores()
        reproduced_val_pred = np.ascontiguousarray(self._last_validation_prediction, dtype=np.float64)
        mse_diff = abs(float(best_fixed["validation"]["MSE"]) - float(self.best.validation["MSE"]))
        mae_diff = abs(float(best_fixed["validation"]["MAE"]) - float(self.best.validation["MAE"]))
        repro_tol = protocol.repetition_tolerance_for_device(self.config.device)
        if mse_diff > max(repro_tol, 1e-6 * max(1.0, abs(float(self.best.validation["MSE"])))):
            raise protocol.T013Error(
                f"best checkpoint validation MSE reproduction mismatch: diff={mse_diff}"
            )
        best_fixed.update(
            {
                "epoch": int(self.best.epoch),
                "updates": int(self.best.updates),
                "reproduction": {
                    "mse_abs_diff": mse_diff,
                    "mae_abs_diff": mae_diff,
                    "status": "pass",
                },
            }
        )
        self.scores["best"] = best_fixed
        fit_diag = self._build_fit_diagnostics(reproduced_val_pred)

        # 恢复模型至末轮状态（便于之后如需继续采样轨迹）
        self.model.load_state_dict(
            {k: v.to(device=self.device, dtype=torch.float32) for k, v in final_model_state.items()}
        )
        status = "sampled" if sampled_stop else "completed"
        return FitResult(
            status=status,
            spec=self.spec,
            learning_rate=self.learning_rate,
            scale=self.scale,
            parameter_count=self.parameter_count,
            init_digest=self.init_digest,
            init_state=deepcopy_state(self.init_state),
            completed_epoch=int(self.completed_epoch),
            updates=int(self.updates),
            history=[dict(r) for r in self.history],
            scores=copy.deepcopy(self.scores),
            update_records=[dict(r) for r in self.update_records],
            epoch_seconds=[float(x) for x in self.epoch_seconds],
            best=self.best.manifest(),
            best_model_state=deepcopy_state(self.best.model_state),
            best_optimizer_state=deepcopy_state(self.best.optimizer_state),
            final_model_state=final_model_state,
            final_optimizer_state=final_optimizer_state,
            best_validation_prediction=np.ascontiguousarray(
                self.best.validation_prediction, dtype=np.float64
            ),
            latest_validation_prediction=latest_val_pred,
            validation_targets=np.ascontiguousarray(self.bundle.validation_targets, dtype=np.float64),
            validation_metrics=dict(self.best.validation),
            fit_diagnostics=fit_diag,
            scientific_identity=dict(self.scientific_identity),
            random_states=capture_random_states(self.config.device),
            best_validation_topk=deepcopy_state(self.best.topk),
            warnings=list(self.warnings),
        )

    def _build_fit_diagnostics(self, val_pred: np.ndarray) -> Dict[str, Any]:
        diag: Dict[str, Any] = {
            "stage": "fit",
            "fold": self.spec.fold,
            "model": self.spec.model,
            "evidence_role": protocol.EVIDENCE_ROLE,
            "eval_labels_used": False,
            "test_labels_used": False,
            "quantiles": {
                "train_scaled_inputs": _quantiles(self.bundle.train_inputs / self.scale),
                "train_scaled_targets": _quantiles(self.bundle.train_targets / self.scale),
                "validation_scaled_inputs": _quantiles(self.bundle.validation_inputs / self.scale),
                "validation_scaled_targets": _quantiles(self.bundle.validation_targets / self.scale),
            },
            "prediction_scale": {
                "validation": {
                    "mean": float(val_pred.mean()),
                    "std": float(val_pred.std(ddof=0)),
                    "min": float(val_pred.min()),
                    "max": float(val_pred.max()),
                    "negative_fraction": float((val_pred < 0).mean()),
                }
            },
        }
        if self.spec.model in ("GRU", "LSTM"):
            zero_pred, _ = predict_recurrent(
                self.model,  # type: ignore[arg-type]
                np.zeros_like(self.bundle.validation_inputs),
                self.scale,
                self.config.node_chunk,
                device=self.config.device,
            )
            _, val_sat = predict_recurrent(
                self.model,  # type: ignore[arg-type]
                self.bundle.validation_inputs,
                self.scale,
                self.config.node_chunk,
                device=self.config.device,
                collect_hidden_stats=True,
            )
            diag["saturation"] = {
                "definition": "fraction of output hidden-sequence elements with abs(h) > 0.99 (LSTM cell state excluded)",
                "validation_fraction": val_sat,
            }
            diag["input_zeroing"] = {
                "max_absolute_prediction_change": float(np.max(np.abs(zero_pred - val_pred))),
                "zeroed_validation_MAE": float(
                    p01_metrics.error_metrics(zero_pred, self.bundle.validation_targets)["MAE"]
                ),
            }
        else:
            diag["topk_saturation_best"] = dict(self.best.topk or {}) if self.best else {}
            diag["relu_zero_fraction_validation_best"] = self._last_validation_relu
            diag["self_loop_policy"] = {
                "add_self_loops": False,
                "cached": False,
                "explicit_unit_self_loops": int(self.bundle.node_count),
                "nonself_edges": 0,
            }
        return diag


def run_trajectory(
    bundle: t013_data.FoldFitBundle,
    config: protocol.BacktestConfig,
    spec: matrix.TrajectorySpec,
    *,
    learning_rate: Optional[float] = None,
    restore: Optional[RestoreState] = None,
    max_epoch: Optional[int] = None,
    on_epoch_complete: Optional[Callable[[TrajectoryRunner], None]] = None,
    clock: Optional[Callable[[], float]] = None,
) -> FitResult:
    lr = float(learning_rate if learning_rate is not None else spec.learning_rate)
    runner = TrajectoryRunner(
        bundle,
        config,
        spec,
        learning_rate=lr,
        restore=restore,
        on_epoch_complete=on_epoch_complete,
        clock=clock,
    )
    return runner.run(max_epoch=max_epoch)


def earliest_best_epoch_from_history(history: Sequence[Mapping[str, Any]]) -> Tuple[int, float]:
    """独立校验 history 中 1..N 的最早最低验证原始单位 MSE 轮次（绝不选 epoch 0）。"""
    if not history:
        raise protocol.T013Error("cannot select best epoch from empty history")
    epochs = [int(row.get("epoch", -1)) for row in history]
    if epochs != list(range(1, len(history) + 1)):
        raise protocol.T013Error("history epochs must be contiguous 1..N without epoch 0")
    mses: List[float] = []
    for row in history:
        val = float(row.get("validation_MSE", float("nan")))
        if not np.isfinite(val) or val < 0.0:
            raise protocol.T013Error(f"epoch {row.get('epoch')} has invalid validation_MSE {val!r}")
        mses.append(val)
    min_mse = min(mses)
    best_epoch = mses.index(min_mse) + 1  # list.index 必然返回最早出现的最小下标
    return int(best_epoch), float(min_mse)


def select_block_learning_rate(
    block: matrix.BlockSpec,
    screening_candidates: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """仅根据当折该模型 seed 0 候选的最低验证原始单位 MSE 选出学习率（平局取较小 lr）。"""
    expected_lrs = tuple(float(v) for v in protocol.MODEL_SPECS[block.model]["learning_rates"])
    if len(screening_candidates) != len(expected_lrs):
        raise protocol.T013Error(
            f"{block.block_id}: expected {len(expected_lrs)} screening candidates, got {len(screening_candidates)}"
        )

    init_digests = set()
    rows: List[Dict[str, Any]] = []
    for cand in screening_candidates:
        protocol.reject_main_split_artifact(cand, label=f"{block.block_id} candidate")
        if cand.get("fold") != block.fold or cand.get("model") != block.model:
            raise protocol.T013Error(f"{block.block_id}: candidate fold/model mismatch")
        if int(cand.get("model_seed", -1)) != 0 or cand.get("stage_role") != "screening":
            raise protocol.T013Error(f"{block.block_id}: selection accepts only seed 0 screening trajectories")
        if cand.get("status") != "completed":
            raise protocol.T013Error(
                f"{block.block_id}: screening candidate {cand.get('trajectory_id')} is not completed"
            )
        val_mse = float(cand["best_validation_mse"])
        val_mae = float(cand["best_validation_mae"])
        lr = float(cand["learning_rate"])
        if not (np.isfinite(val_mse) and np.isfinite(val_mae) and np.isfinite(lr)):
            raise protocol.T013Error(f"{block.block_id}: non-finite candidate score")
        init_digest = str(cand["init_digest"])
        init_digests.add(init_digest)
        rows.append(
            {
                "trajectory_id": str(cand["trajectory_id"]),
                "learning_rate": lr,
                "best_epoch": int(cand["best_epoch"]),
                "best_validation_MSE": val_mse,
                "best_validation_MAE": val_mae,
                "init_digest": init_digest,
                "history_sha256": cand.get("history_sha256"),
                "best_weights_sha256": cand.get("best_weights_sha256"),
                "arrays_sha256": cand.get("arrays_sha256"),
                "validation_prediction_sha256": cand.get("validation_prediction_sha256"),
            }
        )

    observed_lrs = tuple(sorted(r["learning_rate"] for r in rows))
    if observed_lrs != tuple(sorted(expected_lrs)):
        raise protocol.T013Error(
            f"{block.block_id}: candidate learning rates {observed_lrs} != expected {sorted(expected_lrs)}"
        )
    if len(init_digests) != 1:
        raise protocol.T013Error(
            f"{block.block_id}: seed 0 screening candidates have inconsistent init_digest values: {sorted(init_digests)}"
        )

    # 最低 validation MSE 优先；精确平局取较小 learning_rate
    rows.sort(key=lambda r: (float(r["best_validation_MSE"]), float(r["learning_rate"])))
    winner = rows[0]
    tied_lrs = [
        float(r["learning_rate"])
        for r in rows
        if float(r["best_validation_MSE"]) == float(winner["best_validation_MSE"])
    ]
    payload: Dict[str, Any] = {
        "schema_version": protocol.SCHEMA_VERSION,
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "evidence_role": protocol.EVIDENCE_ROLE,
        "block_id": block.block_id,
        "fold": block.fold,
        "model": block.model,
        "selection_metric": "validation original-unit MSE",
        "tie_break": "smaller learning rate on exact tie",
        "eval_labels_used": False,
        "test_labels_used": False,
        "main_split_hyperparams_imported": False,
        "seed0_init_digest": next(iter(init_digests)),
        "selected_learning_rate": float(winner["learning_rate"]),
        "winner_trajectory_id": str(winner["trajectory_id"]),
        "winner_best_epoch": int(winner["best_epoch"]),
        "winner_best_validation_MSE": float(winner["best_validation_MSE"]),
        "winner_best_validation_MAE": float(winner["best_validation_MAE"]),
        "seed0_reused_as_repeat_a": True,
        "tied_learning_rates": tied_lrs,
        "candidates": rows,
        "recorded": protocol.utc_now(),
    }
    payload["selection_sha256"] = protocol.content_sha256(
        {k: v for k, v in payload.items() if k != "recorded"}
    )
    return payload
