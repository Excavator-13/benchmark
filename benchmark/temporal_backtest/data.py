"""P02-T013 两折列投影数据适配、折内 float64 RMS/掩码与 eval/test 列隔离哨兵。

核心约束：
1. 复用 ``benchmark.nograph_baseline.protocol`` 的不可变 ``FOLD_A`` 与 ``FOLD_B``；
2. 拟合/选模/锁定阶段仅解码 ``fit_val_months``（Fold A 21 月、Fold B 24 月），
   绝不解码当折 ``eval`` 目标月或主测试期 ``2023-07..12``；
3. ``report`` 阶段必须经 ``lock.json`` 校验并显式 ``EVAL_ACCESS.arm("report", lock_sha256)``
   后方能解码当折 ``eval`` 列（Fold A 最多 24 月、Fold B 最多 27 月），且永远不解码
   ``2023-04..12``（含 ``2023-07..12``）；
4. 每折独立计算折内 ``float64`` 统一 RMS ``s_fold = max(1, sqrt(sum(y^2)/(N*M_fit)))``
   与 ``fit18_*``/``fit21_*`` 活跃度/常数掩码。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from benchmark.nograph_baseline import data as p01_data
from benchmark.nograph_baseline import metrics as p01_metrics
from benchmark.nograph_baseline import protocol as p01

from . import protocol

MAIN_TEST_MONTHS: Tuple[str, ...] = tuple(p01.MAIN_SPLIT.eval_target_months)  # 2023-07..12
NEVER_DECODED_MONTHS: Tuple[str, ...] = tuple(p01.MONTHS[27:])  # 2023-04..12


class EvalAccessError(RuntimeError):
    """当某阶段越权试图解码当折 eval 目标月或主测试/折外月时抛出。"""


class EvalAccessSentinel:
    """进程级列解码哨兵：记录每次列读取并硬性阻断未授权的 eval / test 解码。"""

    def __init__(self) -> None:
        self._armed_stage: Optional[str] = None
        self._lock_sha256: Optional[str] = None
        self.blocked_attempts: List[Dict[str, Any]] = []
        self.decode_log: List[Dict[str, Any]] = []

    def reset(self) -> None:
        self._armed_stage = None
        self._lock_sha256 = None
        self.blocked_attempts = []
        self.decode_log = []

    @property
    def armed_stage(self) -> Optional[str]:
        return self._armed_stage

    def arm(self, stage: str, lock_sha256: str) -> None:
        if stage != "report":
            raise EvalAccessError(f"only 'report' may arm eval access, got {stage!r}")
        if not isinstance(lock_sha256, str) or not lock_sha256.strip():
            raise EvalAccessError("arming eval access requires a non-empty lock_sha256")
        self._armed_stage = stage
        self._lock_sha256 = str(lock_sha256)
        self.decode_log.append({"event": "armed", "stage": stage, "lock_sha256": self._lock_sha256})

    def disarm(self) -> None:
        self._armed_stage = None
        self._lock_sha256 = None

    def require(self, stage: str, fold: str, months: Sequence[str]) -> None:
        definition = fold_definition(fold)
        requested = set(months)
        # 1. 绝不允许任何阶段解码 2023-04..12（含主测试期 2023-07..12）
        forbidden_never = sorted(requested & set(NEVER_DECODED_MONTHS))
        if forbidden_never:
            self.blocked_attempts.append(
                {
                    "stage": stage,
                    "fold": fold,
                    "months": forbidden_never,
                    "reason": "main test or post-fold-B months (2023-04..12) are permanently forbidden in T013",
                }
            )
            raise EvalAccessError(
                f"stage {stage!r} (fold {fold}) tried to decode forbidden months {forbidden_never}"
            )
        # 2. 不允许超出当折 eval 允许月界
        allowed_all = set(fold_eval_allowed_months(fold))
        outside_fold = sorted(requested - allowed_all)
        if outside_fold:
            self.blocked_attempts.append(
                {
                    "stage": stage,
                    "fold": fold,
                    "months": outside_fold,
                    "reason": f"months outside Fold {fold} horizon",
                }
            )
            raise EvalAccessError(
                f"stage {stage!r} (fold {fold}) tried to decode outside-fold months {outside_fold}"
            )
        # 3. 当折 eval 目标月只能在已验锁 arm('report', lock_sha256) 后读取
        eval_targets = set(definition.eval_target_months)
        eval_overlap = sorted(requested & eval_targets)
        if eval_overlap and (self._armed_stage != "report" or not self._lock_sha256):
            self.blocked_attempts.append(
                {
                    "stage": stage,
                    "fold": fold,
                    "months": eval_overlap,
                    "reason": "eval target months decoded before two-fold lock verification",
                }
            )
            raise EvalAccessError(
                f"stage {stage!r} (fold {fold}) tried to decode eval target months "
                f"{eval_overlap} before two-fold lock admission"
            )

    def record_decode(self, stage: str, fold: str, columns: Sequence[str]) -> None:
        self.decode_log.append(
            {
                "event": "decode",
                "stage": stage,
                "fold": fold,
                "columns": list(columns),
                "armed_stage": self._armed_stage,
            }
        )


EVAL_ACCESS = EvalAccessSentinel()


def fold_definition(fold: str) -> p01.SplitDefinition:
    """返回不可变且经校验的 ``FOLD_A`` 或 ``FOLD_B`` 定义。"""
    protocol.validate_fold(fold)
    definition = p01.resolve_split(fold)
    p01.validate_split_definition(definition)
    if definition.evaluation_split != protocol.EVAL_SPLIT_NAME:
        raise protocol.T013Error(
            f"fold {fold} evaluation_split must be {protocol.EVAL_SPLIT_NAME!r}, "
            f"got {definition.evaluation_split!r}"
        )
    return definition


def fold_fit_months(fold: str) -> Tuple[str, ...]:
    """返回拟合/选模阶段可见观察月份（严格止于验证目标末月）。"""
    definition = fold_definition(fold)
    starts = list(definition.train_starts) + list(definition.validation_starts)
    boundary = max(start + p01.INPUT_LENGTH + p01.HORIZON for start in starts)
    return tuple(p01.MONTHS[:boundary])


def fold_eval_allowed_months(fold: str) -> Tuple[str, ...]:
    """返回解锁 ``report`` 后当折可见观察月份（止于 eval 目标末月）。"""
    definition = fold_definition(fold)
    starts = (
        list(definition.train_starts)
        + list(definition.validation_starts)
        + list(definition.evaluation_starts)
    )
    boundary = max(start + p01.INPUT_LENGTH + p01.HORIZON for start in starts)
    return tuple(p01.MONTHS[:boundary])


def _stack_windows(
    signal: np.ndarray, starts: Sequence[int], offset: int, width: int
) -> np.ndarray:
    return np.ascontiguousarray(
        np.stack([signal[:, int(s) + offset : int(s) + offset + width] for s in starts]).astype(
            np.float64
        )
    )


def _read_projected_table(
    path: Path, columns: Sequence[str], *, stage: str, fold: str
) -> Any:
    import pandas as pd

    if not Path(path).is_file():
        raise protocol.T013Error(f"demand source does not exist: {path}")
    month_cols = [c for c in columns if c in p01.MONTHS]
    EVAL_ACCESS.require(stage, fold, month_cols)
    try:
        frame = pd.read_parquet(path, columns=list(columns))
    except (OSError, ValueError, KeyError) as exc:
        raise protocol.T013Error(
            f"fold {fold}: cannot read demand projection from {path}: {exc}"
        ) from exc
    EVAL_ACCESS.record_decode(stage, fold, columns)
    return frame


def _validate_and_sort_keys_and_values(
    frame: Any, key_columns: Sequence[str], month_columns: Sequence[str], *, fold: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if frame.empty:
        raise protocol.T013Error(f"fold {fold}: demand table has no rows")
    missing_keys = [c for c in key_columns if c not in frame.columns]
    if missing_keys:
        raise protocol.T013Error(f"fold {fold}: missing key columns {missing_keys}")
    missing_months = [m for m in month_columns if m not in frame.columns]
    if missing_months:
        raise protocol.T013Error(f"fold {fold}: missing month columns {missing_months}")

    raw_keys = frame[list(key_columns)].to_numpy()
    key_arr = p01_data._validated_key_array(raw_keys, key_columns, protocol.DATASET)
    if np.unique(key_arr, axis=0).shape[0] != key_arr.shape[0]:
        raise protocol.T013Error(f"fold {fold}: duplicate node identity")

    order = np.lexsort(tuple(key_arr[:, col] for col in range(key_arr.shape[1] - 1, -1, -1)))
    sorted_keys = np.ascontiguousarray(key_arr[order], dtype=np.int64)

    raw_vals = frame[list(month_columns)].to_numpy()[order]
    try:
        native64 = np.asarray(raw_vals, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise protocol.T013Error(f"fold {fold}: month values must be numeric: {exc}") from exc
    if native64.ndim != 2 or native64.shape[1] != len(month_columns):
        raise protocol.T013Error(
            f"fold {fold}: expected shape [N, {len(month_columns)}], got {native64.shape}"
        )
    if not np.isfinite(native64).all():
        raise protocol.T013Error(f"fold {fold}: demand values contain NaN or infinity")
    if (native64 < 0).any():
        raise protocol.T013Error(f"fold {fold}: demand values contain negatives")

    signal32 = np.ascontiguousarray(native64.astype(np.float32))
    if not np.isfinite(signal32).all():
        raise protocol.T013Error(f"fold {fold}: demand values overflowed float32")
    return sorted_keys, np.ascontiguousarray(native64), signal32


def compute_fold_rms(signal_fit64: np.ndarray, definition: p01.SplitDefinition) -> Dict[str, Any]:
    """仅用折内 ``M_fit``（18 或 21）唯一观察月份按 float64 计算统一缩放 RMS。"""
    m_fit = int(definition.fitting_month_count)
    values = np.asarray(signal_fit64, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < m_fit:
        raise protocol.T013Error(
            f"fold {definition.fold}: RMS requires at least {m_fit} columns, got {values.shape}"
        )
    fit_slice = np.ascontiguousarray(values[:, :m_fit], dtype=np.float64)
    square_sum = float(np.sum(fit_slice * fit_slice, dtype=np.float64))
    elements = int(fit_slice.size)
    if elements <= 0:
        raise protocol.T013Error("fold RMS needs at least one element")
    scale = max(1.0, math.sqrt(square_sum / float(elements)))
    return {
        "fold": definition.fold,
        "scope": definition.scope_label,
        "definition": (
            f"s_fold = max(1, sqrt(sum(y[v,t]^2) / (N * {m_fit}))) "
            f"over {definition.fitting_observation_months[0]}..{definition.fitting_observation_months[-1]}"
        ),
        "scale": float(scale),
        "square_sum": square_sum,
        "elements": elements,
        "nodes": int(values.shape[0]),
        "fitting_month_count": m_fit,
        "months": list(definition.fitting_observation_months),
        "dtype": "float64",
    }


def compute_fold_masks(signal_fit64: np.ndarray, definition: p01.SplitDefinition) -> Dict[str, Any]:
    """构建折内 ``fit18_*`` / ``fit21_*`` 活跃度分组与常数掩码。"""
    m_fit = int(definition.fitting_month_count)
    scope = definition.scope_label
    fit_slice = np.asarray(signal_fit64[:, :m_fit], dtype=np.float64)
    activity = np.ascontiguousarray((fit_slice > 0).mean(axis=1), dtype=np.float64)
    groups = p01_data.activity_group_masks(activity)
    constant = np.ascontiguousarray(fit_slice.std(axis=1, ddof=0) == 0, dtype=np.bool_)

    masks: Dict[str, np.ndarray] = {}
    activity_group_masks: Dict[str, np.ndarray] = {}
    for base_name, mask in groups.items():
        scoped = f"{scope}_{base_name}"
        arr = np.ascontiguousarray(mask, dtype=np.bool_)
        masks[f"activity_{scoped}"] = arr
        activity_group_masks[scoped] = arr

    masks[f"nonzero_activity_{scope}"] = activity
    masks[f"constant_{scope}"] = constant
    masks[f"nonconstant_{scope}"] = np.ascontiguousarray(~constant, dtype=np.bool_)
    return {
        "scope": scope,
        "fitting_month_count": m_fit,
        "masks": masks,
        "activity_group_masks": activity_group_masks,
        "constant_group_masks": p01_metrics.constant_group_masks(constant, scope=scope),
        "activity_counts": {k: int(v.sum()) for k, v in activity_group_masks.items()},
        "constant_count": int(constant.sum()),
        "nonconstant_count": int((~constant).sum()),
    }


@dataclass(frozen=True)
class FoldFitBundle:
    """拟合/选模/锁定阶段使用的单折隔离数据包（不含任何 eval 或主测试目标）。"""

    fold: str
    definition: p01.SplitDefinition
    train_inputs: np.ndarray  # [W_train, N, 6] float64
    train_targets: np.ndarray  # [W_train, N, 3] float64
    validation_inputs: np.ndarray  # [1, N, 6] float64
    validation_targets: np.ndarray  # [1, N, 3] float64
    preprocessing_values: np.ndarray  # [N, M_fit] float64
    signal_fit64: np.ndarray  # [N, M_fit_val] float64
    signal_fit32: np.ndarray  # [N, M_fit_val] float32
    node_keys: np.ndarray  # [N, 2] int64
    key_columns: Tuple[str, ...]
    decoded_months: Tuple[str, ...]
    rms_info: Dict[str, Any]
    masks_info: Dict[str, Any]
    source_path: str
    source_sha256: str

    @property
    def node_count(self) -> int:
        return int(self.node_keys.shape[0])

    @property
    def scale(self) -> float:
        return float(self.rms_info["scale"])

    @property
    def node_keys_sha256(self) -> str:
        return p01_data.node_keys_sha256(self.node_keys)

    @property
    def train_starts(self) -> Tuple[int, ...]:
        return tuple(self.definition.train_starts)

    @property
    def validation_starts(self) -> Tuple[int, ...]:
        return tuple(self.definition.validation_starts)

    @property
    def masks(self) -> Dict[str, np.ndarray]:
        return dict(self.masks_info["masks"])

    def padded_signal32_for_fit(self) -> np.ndarray:
        """构造 36 列 float32 缓冲：仅已解码月份有效，其余列填 NaN 毒丸以防泄露。"""
        buf = np.full((self.node_count, p01.N_MONTHS), np.float32(np.nan), dtype=np.float32)
        buf[:, : len(self.decoded_months)] = self.signal_fit32
        return buf

    def assert_no_eval_or_test_labels(self) -> None:
        expected = fold_fit_months(self.fold)
        if tuple(self.decoded_months) != expected:
            raise protocol.T013Error(
                f"fold {self.fold} fit bundle decoded months {tuple(self.decoded_months)} != expected {expected}"
            )
        forbidden = set(self.definition.eval_target_months) | set(NEVER_DECODED_MONTHS)
        leaked = forbidden & set(self.decoded_months)
        if leaked:
            raise protocol.T013Error(
                f"fold {self.fold} fit bundle leaked eval/test months {sorted(leaked)}"
            )

    def identity_payload(self) -> Dict[str, Any]:
        return {
            "scientific_version": protocol.SCIENTIFIC_VERSION,
            "dataset": protocol.DATASET,
            "mode": protocol.MODE,
            "evidence_role": protocol.EVIDENCE_ROLE,
            "fold": self.fold,
            "scope": self.definition.scope_label,
            "fitting_month_count": self.definition.fitting_month_count,
            "key_columns": list(self.key_columns),
            "nodes": self.node_count,
            "node_keys_sha256": self.node_keys_sha256,
            "source_path": self.source_path,
            "source_sha256": self.source_sha256,
            "decoded_months": list(self.decoded_months),
            "train_starts": list(self.train_starts),
            "validation_starts": list(self.validation_starts),
            "scale": self.scale,
        }


@dataclass(frozen=True)
class FoldEvalBundle:
    """仅在 ``report`` 通过 ``lock.json`` 校验后构造的当折评估数据包（含 eval 与 validation）。"""

    fold: str
    definition: p01.SplitDefinition
    validation_inputs: np.ndarray  # [1, N, 6] float64
    validation_targets: np.ndarray  # [1, N, 3] float64
    eval_inputs: np.ndarray  # [1, N, 6] float64
    eval_targets: np.ndarray  # [1, N, 3] float64
    signal_eval64: np.ndarray  # [N, M_eval] float64
    signal_eval32: np.ndarray  # [N, M_eval] float32
    node_keys: np.ndarray  # [N, 2] int64
    key_columns: Tuple[str, ...]
    decoded_months: Tuple[str, ...]
    rms_info: Dict[str, Any]
    masks_info: Dict[str, Any]
    source_path: str
    source_sha256: str

    @property
    def node_count(self) -> int:
        return int(self.node_keys.shape[0])

    @property
    def scale(self) -> float:
        return float(self.rms_info["scale"])

    @property
    def node_keys_sha256(self) -> str:
        return p01_data.node_keys_sha256(self.node_keys)

    def padded_signal32_for_eval(self) -> np.ndarray:
        """构造 36 列 float32 缓冲：仅当折允许月份有效，主测试期及折外填 NaN 毒丸。"""
        buf = np.full((self.node_count, p01.N_MONTHS), np.float32(np.nan), dtype=np.float32)
        buf[:, : len(self.decoded_months)] = self.signal_eval32
        return buf

    def identity_payload(self) -> Dict[str, Any]:
        return {
            "scientific_version": protocol.SCIENTIFIC_VERSION,
            "dataset": protocol.DATASET,
            "mode": protocol.MODE,
            "evidence_role": protocol.EVIDENCE_ROLE,
            "fold": self.fold,
            "eval_split": protocol.EVAL_SPLIT_NAME,
            "eval_starts": list(self.definition.evaluation_starts),
            "eval_target_months": list(self.definition.eval_target_months),
            "nodes": self.node_count,
            "node_keys_sha256": self.node_keys_sha256,
            "source_sha256": self.source_sha256,
            "decoded_months": list(self.decoded_months),
            "scale": self.scale,
        }


def load_fold_fit_bundle(
    fold: str,
    *,
    demand_path: Optional[Path] = None,
    stage: str = "fit",
    min_nodes: int = 6,
) -> FoldFitBundle:
    """列投影读取单折训练+验证月份；物理禁止解码 eval 目标月及 2023-04..12。"""
    definition = fold_definition(fold)
    path = Path(demand_path) if demand_path is not None else p01.demand_path(protocol.DATASET)
    key_columns = p01.node_key_columns(protocol.DATASET)
    months = fold_fit_months(fold)
    columns = list(key_columns) + list(months)

    frame = _read_projected_table(path, columns, stage=stage, fold=fold)
    sorted_keys, signal64, signal32 = _validate_and_sort_keys_and_values(
        frame, key_columns, months, fold=fold
    )
    if sorted_keys.shape[0] < int(min_nodes):
        raise protocol.T013Error(
            f"fold {fold}: EvolveGCN-H requires at least {min_nodes} nodes, got {sorted_keys.shape[0]}"
        )
    source_sha = protocol.sha256_file(path)

    train_inputs = _stack_windows(signal64, definition.train_starts, 0, p01.INPUT_LENGTH)
    train_targets = _stack_windows(signal64, definition.train_starts, p01.INPUT_LENGTH, p01.HORIZON)
    val_inputs = _stack_windows(signal64, definition.validation_starts, 0, p01.INPUT_LENGTH)
    val_targets = _stack_windows(signal64, definition.validation_starts, p01.INPUT_LENGTH, p01.HORIZON)

    rms_info = compute_fold_rms(signal64, definition)
    masks_info = compute_fold_masks(signal64, definition)

    bundle = FoldFitBundle(
        fold=fold,
        definition=definition,
        train_inputs=train_inputs,
        train_targets=train_targets,
        validation_inputs=val_inputs,
        validation_targets=val_targets,
        preprocessing_values=np.ascontiguousarray(
            signal64[:, : definition.fitting_month_count], dtype=np.float64
        ),
        signal_fit64=signal64,
        signal_fit32=signal32,
        node_keys=sorted_keys,
        key_columns=key_columns,
        decoded_months=months,
        rms_info=rms_info,
        masks_info=masks_info,
        source_path=str(path),
        source_sha256=source_sha,
    )
    bundle.assert_no_eval_or_test_labels()
    return bundle


def load_fold_eval_bundle(
    fold: str,
    *,
    demand_path: Optional[Path] = None,
    stage: str = "report",
) -> FoldEvalBundle:
    """解锁后列投影读取单折 eval 数据；未 arm 或触及 2023-04..12 立即拒绝。"""
    definition = fold_definition(fold)
    path = Path(demand_path) if demand_path is not None else p01.demand_path(protocol.DATASET)
    key_columns = p01.node_key_columns(protocol.DATASET)
    months = fold_eval_allowed_months(fold)
    columns = list(key_columns) + list(months)

    frame = _read_projected_table(path, columns, stage=stage, fold=fold)
    sorted_keys, signal64, signal32 = _validate_and_sort_keys_and_values(
        frame, key_columns, months, fold=fold
    )
    source_sha = protocol.sha256_file(path)

    val_inputs = _stack_windows(signal64, definition.validation_starts, 0, p01.INPUT_LENGTH)
    val_targets = _stack_windows(signal64, definition.validation_starts, p01.INPUT_LENGTH, p01.HORIZON)
    eval_inputs = _stack_windows(signal64, definition.evaluation_starts, 0, p01.INPUT_LENGTH)
    eval_targets = _stack_windows(signal64, definition.evaluation_starts, p01.INPUT_LENGTH, p01.HORIZON)

    rms_info = compute_fold_rms(signal64, definition)
    masks_info = compute_fold_masks(signal64, definition)

    return FoldEvalBundle(
        fold=fold,
        definition=definition,
        validation_inputs=val_inputs,
        validation_targets=val_targets,
        eval_inputs=eval_inputs,
        eval_targets=eval_targets,
        signal_eval64=signal64,
        signal_eval32=signal32,
        node_keys=sorted_keys,
        key_columns=key_columns,
        decoded_months=months,
        rms_info=rms_info,
        masks_info=masks_info,
        source_path=str(path),
        source_sha256=source_sha,
    )
