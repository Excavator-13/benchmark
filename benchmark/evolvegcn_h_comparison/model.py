"""T008 EvolveGCN-H 模型封装、确定性环境配置与全序列推理辅助。

本模块通过 ``importlib.util`` 按文件位置安全导入已修复的
``benchmark/graph_method/models/evolvegcnh.py``（严格遵守不向 ``benchmark/graph_method/``
添加或改动任何文件的边界），在其外层对齐历史基线封装：
``raw, W = EvolveGCNH(X, edge_index, None, W)`` -> ``Linear(F.relu(raw))``。

关键不变式：
1. 可训练参数总量固定为 ``315``（``in_channels=6``, ``out_channels=3``）；
2. 图节点总数满足 ``N >= 6``（受限于层内 ``TopK(..., ratio=6/N)`` 固定抽取 6 个节点）；
3. 每次完整轨迹遍历（训练遍历 19 窗、验证窗 1 窗、测试遍历 4 窗或重算验证）起始时，
   演化卷积权重 ``W`` 必须显式重置为 ``None``（即使用层内可学习的 ``initial_weight``）；
4. 执行确定性控制（CPU 单线程与 CUDA ``float32`` / 禁用 TF32 /
   ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` / ``use_deterministic_algorithms(True)``）。
"""

from __future__ import annotations

import copy
import importlib.util
import os
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from . import artifacts
from . import protocol

_LOADED_EVOLVEGCNH_CLASS: Optional[type] = None


def load_evolvegcnh_class() -> type:
    """按文件路径安全加载 ``benchmark/graph_method/models/evolvegcnh.py`` 的 EvolveGCNH。"""
    global _LOADED_EVOLVEGCNH_CLASS
    if _LOADED_EVOLVEGCNH_CLASS is not None:
        return _LOADED_EVOLVEGCNH_CLASS
    module_path = artifacts.repo_root() / "benchmark" / "graph_method" / "models" / "evolvegcnh.py"
    if not module_path.is_file():
        raise protocol.ProtocolError(f"missing EvolveGCNH implementation at {module_path}")
    module_name = "_t008_imported_evolvegcnh"
    spec = importlib.util.spec_from_file_location(module_name, str(module_path))
    if spec is None or spec.loader is None:
        raise protocol.ProtocolError(f"cannot create import spec for {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    cls = getattr(module, "EvolveGCNH", None)
    if cls is None:
        raise protocol.ProtocolError(f"{module_path} does not export EvolveGCNH")
    _LOADED_EVOLVEGCNH_CLASS = cls
    return cls


class EvolveGCNHForecaster(nn.Module):
    """封装 ``EvolveGCNH(N, 6) + ReLU + Linear(6, 3)`` 的跨快照图时序预测器。"""

    def __init__(
        self,
        num_nodes: int,
        *,
        window_size: int = protocol.WINDOW_SIZE,
        pred_length: int = protocol.HORIZON,
        add_self_loops: bool = True,
        cached: bool = False,
    ):
        super().__init__()
        if int(num_nodes) < protocol.MIN_NODES_EVOLVEGCNH:
            raise protocol.ProtocolError(
                f"EvolveGCNH requires num_nodes >= {protocol.MIN_NODES_EVOLVEGCNH}, got {num_nodes}"
            )
        if int(window_size) != protocol.WINDOW_SIZE or int(pred_length) != protocol.HORIZON:
            raise protocol.ProtocolError(
                f"expected window_size={protocol.WINDOW_SIZE}, pred_length={protocol.HORIZON}, "
                f"got ({window_size}, {pred_length})"
            )
        evolvegcnh_cls = load_evolvegcnh_class()
        self.num_nodes = int(num_nodes)
        self.window_size = int(window_size)
        self.pred_length = int(pred_length)
        self.add_self_loops = bool(add_self_loops)
        self.cached = bool(cached)
        if self.cached:
            raise protocol.ProtocolError("EvolveGCN-H adjacency caching must stay disabled")
        self.recurrent = evolvegcnh_cls(
            num_of_nodes=self.num_nodes,
            in_channels=self.window_size,
            improved=False,
            cached=self.cached,
            normalize=True,
            add_self_loops=self.add_self_loops,
        )
        self.linear = nn.Linear(self.window_size, self.pred_length)

    def forward_step(
        self,
        x_step: torch.Tensor,
        edge_index: torch.Tensor,
        previous_weight: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """单快照前向演化：返回 ``(预测 [N, 3], 演化后权重 W, ReLU隐状态 [N, 6])``。"""
        raw, next_weight = self.recurrent(x_step, edge_index, None, previous_weight)
        activated = F.relu(raw)
        output = self.linear(activated)
        return output, next_weight, activated

    def forward_sequence(
        self,
        windows_x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """按快照顺序遍历 ``windows_x [T, N, 6]``；每次遍历强制从 ``W=None`` 开始。"""
        if windows_x.ndim != 3 or windows_x.shape[1] != self.num_nodes or windows_x.shape[2] != self.window_size:
            raise protocol.ProtocolError(
                f"expected windows_x shape [T, {self.num_nodes}, {self.window_size}], got {tuple(windows_x.shape)}"
            )
        weight: Optional[torch.Tensor] = None
        outputs: List[torch.Tensor] = []
        relu_zero_counts = 0
        relu_elements = 0
        for step in range(int(windows_x.shape[0])):
            pred, weight, activated = self.forward_step(windows_x[step], edge_index, weight)
            outputs.append(pred)
            relu_zero_counts += int((activated == 0).sum().item())
            relu_elements += int(activated.numel())
        relu_zero_fraction = (
            float(relu_zero_counts / relu_elements) if relu_elements > 0 else 0.0
        )
        return torch.stack(outputs, dim=0), torch.tensor(
            relu_zero_fraction, dtype=torch.float64, device=windows_x.device
        )


def resolve_device(device: str) -> torch.device:
    if device == "cuda":
        if not torch.cuda.is_available():
            raise protocol.ProtocolError("CUDA execution requested, but torch.cuda.is_available() is False")
        return torch.device("cuda", 0)
    if device == "cpu":
        return torch.device("cpu")
    raise protocol.ProtocolError(f"unsupported device {device!r}")


def set_determinism(seed: int, threads: int, device: str) -> None:
    """配置协议要求的全链路 CPU/CUDA 确定性参数与随机种子。"""
    if int(threads) != 1:
        raise protocol.ProtocolError(f"threads must be 1, got {threads}")
    resolved = resolve_device(device)
    if resolved.type == "cuda":
        cublas_cfg = os.environ.get("CUBLAS_WORKSPACE_CONFIG", "")
        if cublas_cfg not in {":4096:8", ":16:8"}:
            if torch.cuda.is_initialized():
                raise protocol.ProtocolError(
                    "CUDA is already initialized without CUBLAS_WORKSPACE_CONFIG=:4096:8 or :16:8"
                )
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(int(threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if resolved.type == "cuda":
        torch.cuda.init()
        torch.cuda.manual_seed_all(int(seed))
    torch.use_deterministic_algorithms(True)


def build_model(
    num_nodes: int,
    config: protocol.FitConfig,
    *,
    add_self_loops: bool = True,
) -> EvolveGCNHForecaster:
    """按给定 seed 与设备构建确定性初始化的 EvolveGCN-H 预测模型。"""
    protocol.validate_model(config.model)
    set_determinism(config.seed, config.threads, config.device)
    model = EvolveGCNHForecaster(
        num_nodes=num_nodes,
        window_size=protocol.WINDOW_SIZE,
        pred_length=protocol.HORIZON,
        add_self_loops=add_self_loops,
    )
    model.to(resolve_device(config.device), dtype=torch.float32)
    return model


def build_optimizer(model: nn.Module, learning_rate: float) -> torch.optim.Adam:
    """构建冻结超参的 Adam 优化器（仅默认超参，无权重衰减与 AMSGrad）。"""
    return torch.optim.Adam(
        model.parameters(),
        lr=float(learning_rate),
        betas=protocol.ADAM_BETAS,
        eps=protocol.ADAM_EPS,
        weight_decay=protocol.WEIGHT_DECAY,
        amsgrad=protocol.AMSGRAD,
    )


def parameter_count_report(model: EvolveGCNHForecaster) -> Dict[str, Any]:
    """核对可训练参数总量及模块分解，确保精确等于 315。"""
    per_tensor = {name: int(param.numel()) for name, param in model.named_parameters() if param.requires_grad}
    observed = int(sum(per_tensor.values()))
    expected = int(protocol.PARAMETER_COUNT_EVOLVEGCNH)
    return {
        "model": "EvolveGCNH",
        "observed": observed,
        "protocol_expected": expected,
        "matches_protocol_architecture": observed == expected,
        "trainable_tensors": per_tensor,
        "min_nodes_required": protocol.MIN_NODES_EVOLVEGCNH,
        "num_nodes": model.num_nodes,
    }


def deepcopy_state(obj: Any) -> Any:
    """深拷贝模型或优化器状态至独立 CPU 内存，防止后续就地修改污染。"""
    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu").clone()
    if isinstance(obj, dict):
        return {k: deepcopy_state(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [deepcopy_state(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(deepcopy_state(v) for v in obj)
    return copy.deepcopy(obj)


def capture_random_states(device: str) -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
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


def reset_cuda_peak_stats(device: str) -> None:
    resolved = resolve_device(device)
    if resolved.type == "cuda":
        torch.cuda.init()
        torch.cuda.synchronize(resolved)
        torch.cuda.reset_peak_memory_stats(resolved)


def cuda_peak_memory_stats(device: str) -> Dict[str, Optional[int]]:
    resolved = resolve_device(device)
    if resolved.type != "cuda":
        return {
            "device": "cpu",
            "max_memory_allocated_bytes": None,
            "max_memory_reserved_bytes": None,
        }
    torch.cuda.synchronize(resolved)
    return {
        "device": torch.cuda.get_device_name(resolved),
        "max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated(resolved)),
        "max_memory_reserved_bytes": int(torch.cuda.max_memory_reserved(resolved)),
    }


def edge_index_tensor(edge_index: np.ndarray, device: str) -> torch.Tensor:
    """将 ``[2, E]`` numpy int64 边表转换为指定设备上的连续 ``torch.long`` 张量。"""
    resolved = resolve_device(device)
    arr = np.ascontiguousarray(edge_index, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[0] != 2:
        raise protocol.ProtocolError(f"edge_index must have shape [2, E], got {arr.shape}")
    return torch.from_numpy(arr).to(device=resolved, dtype=torch.long)


def predict_sequence(
    model: EvolveGCNHForecaster,
    windows_raw: np.ndarray,
    edge_index: np.ndarray,
    scale: float,
    device: str,
) -> Tuple[np.ndarray, float]:
    """在固定模型权重与显式 ``W=None`` 起点下前向预测并还原为 float64 原始单位。"""
    resolved = resolve_device(device)
    edge_tensor = edge_index_tensor(edge_index, device)
    x_scaled = torch.from_numpy(
        (np.asarray(windows_raw, dtype=np.float64) / float(scale)).astype(np.float32)
    ).to(device=resolved, dtype=torch.float32)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            pred_scaled, relu_zero_frac = model.forward_sequence(x_scaled, edge_tensor)
            pred_orig = pred_scaled.detach().to("cpu", dtype=torch.float64).numpy() * float(scale)
            return np.ascontiguousarray(pred_orig, dtype=np.float64), float(relu_zero_frac.item())
    finally:
        model.train(was_training)
