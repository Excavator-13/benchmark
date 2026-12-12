"""T008 EvolveGCN-H 协议需求数据适配器：规范身份标识与阶段隔离数组切分。

本模块复用 P01 的规范需求加载与校验逻辑，同时显式允许 ``r0``、``region``、``r1`` 三粒度
``count`` 模式，执行：
1. 节点数下限（``N >= 6``）、36 个连续月列、有限非负值、无重复且严格升序节点键校验；
2. 发布模式下 ``r0``/``region``/``r1`` 网格规模与稠密节点下标公式校验；
3. 训练/验证数组（仅观测月份 ``0..29``）与 ``report`` 阶段四窗口测试数组（``24..27``）的硬隔离；
4. 27 个训练观察月统一 RMS 缩放、训练期活跃度分层掩码，以及 5 项朴素基线和 SharedRidge 基线计算。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from benchmark.nograph_baseline import data as p01_data
from benchmark.nograph_baseline import metrics as p01_metrics
from benchmark.nograph_baseline import protocol as p01
from benchmark.nograph_baseline import ridge as p01_ridge
from benchmark.nograph_baseline.data import DemandData

from . import protocol


@dataclass(frozen=True)
class FitArrays:
    """仅包含训练与验证观测的数组容器，严禁接触任何测试窗口标签。"""

    train_inputs: np.ndarray  # [19, N, 6]
    train_targets: np.ndarray  # [19, N, 3]
    validation_inputs: np.ndarray  # [1, N, 6]
    validation_targets: np.ndarray  # [1, N, 3]
    preprocessing_values: np.ndarray  # [N, 27] float64
    node_keys: np.ndarray  # int64 [N, K]
    key_columns: Tuple[str, ...]
    observation_months: Tuple[str, ...]
    dataset: str
    mode: str

    @property
    def node_count(self) -> int:
        return int(self.train_inputs.shape[1])

    @property
    def train_starts(self) -> Tuple[int, ...]:
        return tuple(p01.MAIN_SPLIT.train_starts)

    @property
    def validation_starts(self) -> Tuple[int, ...]:
        return tuple(p01.MAIN_SPLIT.validation_starts)

    def assert_no_test_labels(self) -> None:
        """若存在测试目标月越界或边界滑动，则立即抛出 ProtocolError。"""
        boundary = protocol.fit_observation_month_count()
        expected = tuple(p01.MONTHS[:boundary])
        if tuple(self.observation_months) != expected:
            raise protocol.ProtocolError(
                "fit observations must stop at the last validation month "
                f"{expected[-1]}, got {tuple(self.observation_months)}"
            )
        test_months = {
            month
            for start in p01.MAIN_SPLIT.evaluation_starts
            for month in p01.window_target_months(start)
        }
        leaked = test_months & set(self.observation_months)
        if leaked:
            raise protocol.ProtocolError(
                f"fit arrays contain test target months {sorted(leaked)}"
            )


@dataclass(frozen=True)
class ReportArrays:
    """仅由显式 report 阶段构建的四窗口滚动测试数组。"""

    test_inputs: np.ndarray  # [4, N, 6]
    test_targets: np.ndarray  # [4, N, 3]
    starts: Tuple[int, ...]
    node_keys: np.ndarray


class DemandDataAdapter:
    """已校验需求表及其阶段作用域数组与统计量构建器。"""

    def __init__(self, demand: DemandData):
        protocol.validate_dataset(demand.data_name)
        protocol.validate_mode(demand.mode)
        if demand.node_count < protocol.MIN_NODES_EVOLVEGCNH:
            raise protocol.ProtocolError(
                f"{demand.data_name}: EvolveGCN-H requires at least "
                f"{protocol.MIN_NODES_EVOLVEGCNH} nodes, got {demand.node_count}"
            )
        if demand.signal.shape != (demand.node_count, p01.N_MONTHS):
            raise protocol.ProtocolError(
                f"{demand.data_name}: expected [N, {p01.N_MONTHS}] observations, "
                f"got {demand.signal.shape}"
            )
        if not np.all(np.isfinite(demand.signal)) or np.any(demand.signal < 0):
            raise protocol.ProtocolError(
                f"{demand.data_name}: demand signal must be finite and nonnegative"
            )
        expected_keys = p01.node_key_columns(demand.data_name, allow_r1=True)
        if tuple(demand.key_columns) != tuple(expected_keys):
            raise protocol.ProtocolError(
                f"{demand.data_name}: expected key columns {list(expected_keys)}, "
                f"got {list(demand.key_columns)}"
            )
        key_array = np.ascontiguousarray(demand.key_array, dtype=np.int64)
        if key_array.ndim != 2 or key_array.shape[1] != len(expected_keys):
            raise protocol.ProtocolError(
                f"{demand.data_name}: malformed key array shape {key_array.shape}"
            )
        for index in range(1, key_array.shape[0]):
            if tuple(key_array[index - 1].tolist()) >= tuple(key_array[index].tolist()):
                raise protocol.ProtocolError(
                    f"{demand.data_name}: node keys are not strictly sorted ascending at row {index}"
                )
        self.demand = demand
        self.dataset = demand.data_name
        self.mode = demand.mode
        self.signal = np.ascontiguousarray(demand.signal.astype(np.float64))
        self.node_keys = key_array
        self.key_columns = tuple(demand.key_columns)
        protocol.validate_split()

    @property
    def node_count(self) -> int:
        return int(self.node_keys.shape[0])

    @property
    def keys_sha256(self) -> str:
        return p01_data.node_keys_sha256(self.node_keys)

    @property
    def is_fixture(self) -> bool:
        return self.demand.source_path.startswith("<")

    def identity(self) -> Dict[str, Any]:
        return {
            "dataset": self.dataset,
            "mode": self.mode,
            "key_columns": list(self.key_columns),
            "nodes": self.node_count,
            "months": len(p01.MONTHS),
            "node_keys_sha256": self.keys_sha256,
            "source_path": self.demand.source_path,
            "source_sha256": self.demand.source_sha256,
            "source_kind": "in_memory_fixture" if self.is_fixture else "parquet",
        }

    def provenance(self) -> Dict[str, Any]:
        """返回用于溯源与一致比对的需求身份载体。"""
        return self.identity()

    def fit_arrays(self) -> FitArrays:
        """返回训练/验证阶段数组；严禁暴露任何测试目标标签。"""
        boundary = protocol.fit_observation_month_count()
        months = tuple(p01.MONTHS[:boundary])
        train_starts = tuple(p01.MAIN_SPLIT.train_starts)
        validation_starts = tuple(p01.MAIN_SPLIT.validation_starts)
        arrays = FitArrays(
            train_inputs=_stack(self.signal, train_starts, 0, p01.INPUT_LENGTH),
            train_targets=_stack(
                self.signal, train_starts, p01.INPUT_LENGTH, p01.HORIZON
            ),
            validation_inputs=_stack(
                self.signal, validation_starts, 0, p01.INPUT_LENGTH
            ),
            validation_targets=_stack(
                self.signal, validation_starts, p01.INPUT_LENGTH, p01.HORIZON
            ),
            preprocessing_values=np.ascontiguousarray(
                self.signal[:, : p01.TRAIN_OBSERVATION_MONTH_COUNT]
            ),
            node_keys=self.node_keys.copy(),
            key_columns=self.key_columns,
            observation_months=months,
            dataset=self.dataset,
            mode=self.mode,
        )
        arrays.assert_no_test_labels()
        return arrays

    def report_arrays(self) -> ReportArrays:
        """仅由显式 report 阶段构建四窗口测试数组（start=24..27）。"""
        starts = tuple(p01.MAIN_SPLIT.evaluation_starts)
        if starts != (24, 25, 26, 27):
            raise protocol.ProtocolError(
                f"the main split no longer fixes test starts 24..27: {starts}"
            )
        highest = max(start + p01.INPUT_LENGTH + p01.HORIZON for start in starts)
        if highest > self.signal.shape[1]:
            raise protocol.ProtocolError(
                f"test windows need {highest} months, data has {self.signal.shape[1]}"
            )
        return ReportArrays(
            test_inputs=_stack(self.signal, starts, 0, p01.INPUT_LENGTH),
            test_targets=_stack(self.signal, starts, p01.INPUT_LENGTH, p01.HORIZON),
            starts=starts,
            node_keys=self.node_keys.copy(),
        )

    def training_rms(self) -> Dict[str, Any]:
        """计算 27 个唯一训练观察月（0..26）上的统一 RMS 缩放标量。"""
        values = self.signal[:, : p01.TRAIN_OBSERVATION_MONTH_COUNT]
        square_sum = float(np.sum(values * values, dtype=np.float64))
        elements = int(values.size)
        scale = protocol.normalization_scale(square_sum, elements)
        return {
            "definition": (
                "s = max(1, sqrt(sum(y[v,t]^2) / (N*27))) over all nodes and the "
                "27 unique training observation months 2021-01..2023-03"
            ),
            "scale": scale,
            "square_sum": square_sum,
            "elements": elements,
            "nodes": self.node_count,
            "months": list(protocol.train_observation_months()),
            "dtype": "float64",
            "input_identity": {
                "dataset": self.dataset,
                "source_sha256": self.demand.source_sha256,
                "node_keys_sha256": self.keys_sha256,
                "train_month_count": p01.TRAIN_OBSERVATION_MONTH_COUNT,
            },
        }

    def training_masks(self) -> Dict[str, np.ndarray]:
        """计算基于 27 个训练观察月活跃度与常数的节点分组掩码。"""
        values = self.signal[:, : p01.TRAIN_OBSERVATION_MONTH_COUNT]
        activity = (values > 0).mean(axis=1).astype(np.float64)
        groups = p01_data.activity_group_masks(activity)
        constant = values.std(axis=1, ddof=0) == 0
        masks: Dict[str, np.ndarray] = {
            f"activity_{name}": np.ascontiguousarray(mask)
            for name, mask in groups.items()
        }
        masks["nonzero_activity_train27"] = activity
        masks["constant_train27"] = np.ascontiguousarray(constant)
        masks["nonconstant_train27"] = np.ascontiguousarray(~constant)
        return masks


def _stack(
    signal: np.ndarray, starts: Sequence[int], offset: int, width: int
) -> np.ndarray:
    return np.ascontiguousarray(
        np.stack(
            [signal[:, start + offset : start + offset + width] for start in starts]
        ).astype(np.float64)
    )


def assert_published_demand(data: DemandDataAdapter) -> None:
    """校验真实发布表是否精确符合 r0/region/r1 的规范网格规模与稠密公式。"""
    spec = protocol.published_demand_spec(data.dataset)
    if data.node_count != int(spec["nodes"]):
        raise protocol.ProtocolError(
            f"{data.dataset}: expected {spec['nodes']} published nodes, got {data.node_count}"
        )
    expected_key_cols = tuple(p01.node_key_columns(data.dataset, allow_r1=True))
    if tuple(data.key_columns) != expected_key_cols:
        raise protocol.ProtocolError(
            f"{data.dataset}: expected key columns {list(expected_key_cols)}, got {list(data.key_columns)}"
        )
    contexts = data.node_keys[:, 0]
    skills = data.node_keys[:, 1]
    expected_contexts = tuple(int(v) for v in spec["contexts"])
    ctx_min, ctx_max = min(expected_contexts), max(expected_contexts)
    skill_min, skill_max = int(spec["skills"][0]), int(spec["skills"][1])
    stride = int(protocol.PUBLISHED_CONTEXT_STRIDE)
    if int(contexts.min()) != ctx_min or int(contexts.max()) != ctx_max:
        raise protocol.ProtocolError(
            f"{data.dataset}: context id range [{int(contexts.min())}, {int(contexts.max())}] "
            f"!= expected [{ctx_min}, {ctx_max}]"
        )
    if int(skills.min()) != skill_min or int(skills.max()) != skill_max:
        raise protocol.ProtocolError(
            f"{data.dataset}: skill_id range [{int(skills.min())}, {int(skills.max())}] "
            f"!= expected [{skill_min}, {skill_max}]"
        )
    expected_indices = contexts * stride + skills
    actual_indices = np.arange(data.node_count, dtype=np.int64)
    if not np.array_equal(expected_indices, actual_indices):
        raise protocol.ProtocolError(
            f"{data.dataset}: node order violates dense cartesian formula node_idx == ctx * {stride} + skill_id"
        )


def load_demand_data(
    data_name: str,
    *,
    mode: str = "count",
    demand_path: Optional[Path] = None,
    months: Optional[Sequence[str]] = None,
    require_published_shape: Optional[bool] = None,
) -> DemandDataAdapter:
    """加载并校验正式或自定义 Parquet 需求表。"""
    protocol.validate_dataset(data_name)
    protocol.validate_mode(mode)
    demand = p01_data.load_demand(
        data_name, mode=mode, demand_path=demand_path, months=months, allow_r1=True
    )
    adapter = DemandDataAdapter(demand)
    should_check_published = (
        (demand_path is None and months is None)
        if require_published_shape is None
        else bool(require_published_shape)
    )
    if should_check_published:
        assert_published_demand(adapter)
    return adapter


def from_arrays(
    data_name: str,
    keys: Sequence[Sequence[int]],
    signal: np.ndarray,
    *,
    mode: str = "count",
    source_path: str = "<in-memory fixture>",
    source_sha256: str = "in-memory",
) -> DemandDataAdapter:
    """在内存中构建并校验合成测试需求数组（仅用于单测 fixture）。"""
    protocol.validate_dataset(data_name)
    protocol.validate_mode(mode)
    demand = p01_data.from_arrays(
        data_name,
        keys,
        signal,
        mode=mode,
        source_path=source_path,
        source_sha256=source_sha256,
        allow_r1=True,
    )
    return DemandDataAdapter(demand)


def naive_validation_baselines(arrays: FitArrays) -> Dict[str, Any]:
    """仅基于训练与验证观测计算 5 项 P01 朴素基线验证得分。"""
    inputs = np.asarray(arrays.validation_inputs, dtype=np.float64)
    targets = np.asarray(arrays.validation_targets, dtype=np.float64)
    observations = np.asarray(arrays.preprocessing_values, dtype=np.float64)
    start = int(arrays.validation_starts[0])
    seasonal_begin = start + p01.INPUT_LENGTH - 12
    if seasonal_begin < 0:
        raise protocol.ProtocolError(
            "SeasonalNaive12 needs twelve months of history before the validation "
            f"window; start {start} would begin at {seasonal_begin}"
        )
    train_mean27 = observations.mean(axis=1, keepdims=True)
    predictions = {
        "Zero": np.zeros_like(targets),
        "LastValue": np.repeat(inputs[:, :, -1:], p01.HORIZON, axis=2),
        "WindowMean6": np.repeat(inputs.mean(axis=2, keepdims=True), p01.HORIZON, axis=2),
        "TrainMean27": np.broadcast_to(train_mean27[None, :, :], targets.shape),
        "SeasonalNaive12": observations[
            None, :, seasonal_begin : seasonal_begin + p01.HORIZON
        ],
    }
    scores: Dict[str, Any] = {}
    for name, prediction in predictions.items():
        record = p01_metrics.error_metrics(prediction, targets)
        scores[name] = {
            "MSE": float(record["MSE"]),
            "MAE": float(record["MAE"]),
            "elements": int(record["elements"]),
        }
    return {
        "stage": "fit",
        "test_labels_used": False,
        "split": "validation",
        "starts": list(arrays.validation_starts),
        "validation_target_months": list(
            p01.MAIN_SPLIT.target_months_for("validation")
        ),
        "information_budget": {
            "SeasonalNaive12": "twelve months of pre-window history",
        },
        "scores": scores,
    }


def fit_shared_ridge_reference(
    data: DemandDataAdapter,
    *,
    lambdas: Sequence[float] = p01.LAMBDA_CANDIDATES,
) -> Dict[str, Any]:
    """完全基于训练期 ``0..18`` 与验证窗 ``21`` 拟合并选择 P01 SharedRidge 参考。"""
    arrays = data.fit_arrays()
    arrays.assert_no_test_labels()
    stats = p01_ridge.compute_training_stats(data.signal, definition=p01.MAIN_SPLIT)
    x_train, y_train = p01_ridge.build_design(
        data.signal, stats, arrays.train_starts
    )
    x_val, y_val = p01_ridge.build_design(
        data.signal, stats, arrays.validation_starts
    )
    candidates = p01_ridge.fit_candidates(
        x_train, y_train, x_val, y_val, stats, backend="numpy", lambdas=lambdas
    )
    selected = p01_ridge.select_lambda(candidates)
    chosen = selected["selected_candidate"]
    return {
        "stats": stats,
        "candidate": chosen,
        "selected_lambda": float(selected["selected_lambda"]),
        "validation": {
            "lambda": float(chosen["lambda"]),
            "validation_mse": float(chosen["validation_MSE"]),
            "validation_mae": float(chosen["validation_MAE"]),
        },
        "candidates": selected["candidate_table"],
    }


def evaluate_report_baselines(
    data: DemandDataAdapter,
    report_arrays: ReportArrays,
    ridge_reference: Mapping[str, Any],
) -> Dict[str, np.ndarray]:
    """仅在显式 report 阶段计算测试四窗口的 LastValue 与冻结 SharedRidge 预测。"""
    targets = np.asarray(report_arrays.test_targets, dtype=np.float64)
    inputs = np.asarray(report_arrays.test_inputs, dtype=np.float64)
    last_value = np.repeat(inputs[:, :, -1:], p01.HORIZON, axis=2)

    stats = ridge_reference["stats"]
    candidate = ridge_reference["candidate"]
    x_test, y_test_std = p01_ridge.build_design(
        data.signal, stats, report_arrays.starts
    )
    ridge_pred = p01_ridge.predict_from_standardized(
        x_test, stats, candidate["W"], candidate["b"]
    ).reshape(targets.shape)
    y_test_orig = stats.inverse_nodes_last(
        y_test_std.reshape(targets.shape)
    )
    if not np.allclose(y_test_orig, targets, atol=1e-12, rtol=0.0):
        raise protocol.ProtocolError(
            "SharedRidge test target layout does not match ReportArrays"
        )
    return {
        "LastValue": np.ascontiguousarray(last_value, dtype=np.float64),
        "SharedRidge": np.ascontiguousarray(ridge_pred, dtype=np.float64),
    }
    return {
        "LastValue": np.ascontiguousarray(last_value, dtype=np.float64),
        "SharedRidge": np.ascontiguousarray(ridge_pred, dtype=np.float64),
    }
