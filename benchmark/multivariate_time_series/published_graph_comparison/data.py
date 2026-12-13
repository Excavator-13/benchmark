"""Stage-scoped demand loading for the T007 published-graph comparison.

The fit loader decodes **only** the node keys and the observation months needed
through the validation target (2021-01..2023-06, 30 columns).  The four test
windows 24..27 are built exclusively by :func:`load_report_arrays`, which
requires an explicitly armed :data:`TEST_ACCESS` sentinel.  Training, validation
and an unadmitted report therefore cannot decode a test-period observation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from benchmark.multivariate_time_series.temporal import data as t006_data
from benchmark.nograph_baseline import data as p01_data
from benchmark.nograph_baseline import protocol as p01

from . import protocol

MONTH_COLUMN_PATTERN = "%Y-%m"

__all__ = [
    "TestAccessError",
    "TestAccessSentinel",
    "TEST_ACCESS",
    "FitData",
    "ReportData",
    "identity",
    "load_fit_arrays",
    "load_report_arrays",
    "fit_arrays_from_signal",
    "report_arrays_from_signal",
    "training_masks",
    "training_rms",
    "node_keys_sha256",
    "month_columns",
]


class TestAccessError(RuntimeError):
    """Raised when a stage tries to decode test-period observations too early."""


class TestAccessSentinel:
    """Tracks every decode request and refuses test months unless armed.

    The sentinel is intentionally process-global: a fit helper that forgets to
    pass a flag still runs into the same gate.  Tests can inspect
    ``blocked_attempts`` and ``decode_log`` to prove isolation.
    """

    def __init__(self) -> None:
        self._armed_stage: Optional[str] = None
        self.blocked_attempts: List[Dict[str, Any]] = []
        self.decode_log: List[Dict[str, Any]] = []

    def reset(self) -> None:
        self._armed_stage = None
        self.blocked_attempts = []
        self.decode_log = []

    @property
    def armed_stage(self) -> Optional[str]:
        return self._armed_stage

    def arm(self, stage: str) -> None:
        if not stage:
            raise TestAccessError("a test-access stage name is required")
        self._armed_stage = str(stage)
        self.decode_log.append({"stage": stage, "armed": True})

    def disarm(self) -> None:
        self._armed_stage = None

    def require(self, stage: str, months: Sequence[str]) -> None:
        test_months = set(p01.MAIN_SPLIT.eval_target_months) | {
            p01.MONTHS[index]
            for index in range(
                protocol.FIT_OBSERVATION_MONTH_COUNT, p01.N_MONTHS
            )
        }
        requested = set(months)
        if not requested & test_months:
            return
        if self._armed_stage is None:
            self.blocked_attempts.append(
                {
                    "stage": stage,
                    "months": sorted(requested & test_months),
                    "reason": "test observations decoded before report admission",
                }
            )
            raise TestAccessError(
                f"stage {stage!r} tried to decode test-period observations "
                f"{sorted(requested & test_months)} before an admitted report"
            )
        self.decode_log.append(
            {
                "stage": stage,
                "armed_stage": self._armed_stage,
                "months": sorted(requested & test_months),
            }
        )

    def record_fit_decode(self, columns: Sequence[str], dataset: str) -> None:
        self.decode_log.append(
            {
                "stage": "fit",
                "dataset": dataset,
                "decoded_columns": list(columns),
                "test_months_decoded": [],
            }
        )


TEST_ACCESS = TestAccessSentinel()


def node_keys_sha256(key_array: np.ndarray) -> str:
    return p01_data.node_keys_sha256(key_array)


def month_columns(months: Sequence[str]) -> List[str]:
    return list(months)


def _context_columns(dataset: str) -> Tuple[str, ...]:
    return p01.context_columns(dataset, allow_r1=True)


def _key_columns(dataset: str) -> Tuple[str, ...]:
    return p01.node_key_columns(dataset, allow_r1=True)


def _read_projected_frame(path: Path, columns: Sequence[str], dataset: str) -> Any:
    import pandas as pd

    if not path.is_file():
        raise protocol.ProtocolError(f"{dataset}: demand source does not exist: {path}")
    try:
        frame = pd.read_parquet(path, columns=list(columns))
    except (OSError, ValueError) as exc:
        raise protocol.ProtocolError(
            f"{dataset}: cannot read demand projection {path}: {exc}"
        ) from exc
    return frame


def _validate_keys(frame: Any, key_columns: Sequence[str], dataset: str) -> np.ndarray:
    values = np.asarray(frame[list(key_columns)].to_numpy(dtype=np.float64))
    if values.ndim != 2:
        raise protocol.ProtocolError(f"{dataset}: key columns must be two-dimensional")
    if not np.isfinite(values).all():
        raise protocol.ProtocolError(f"{dataset}: node keys contain NaN or infinity")
    if not np.equal(values, np.floor(values)).all():
        raise protocol.ProtocolError(f"{dataset}: node keys contain non-integer values")
    keys = np.ascontiguousarray(values.astype(np.int64))
    if np.unique(keys, axis=0).shape[0] != keys.shape[0]:
        raise protocol.ProtocolError(f"{dataset}: duplicate node identity")
    return keys


def _canonical_order(keys: np.ndarray) -> np.ndarray:
    return np.lexsort(
        tuple(keys[:, column] for column in range(keys.shape[1] - 1, -1, -1))
    )


def _validate_observations(
    values: np.ndarray, columns: Sequence[str], dataset: str
) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 2 or array.shape[1] != len(columns):
        raise protocol.ProtocolError(
            f"{dataset}: observation projection must be [N, {len(columns)}]"
        )
    try:
        numeric = array.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise protocol.ProtocolError(
            f"{dataset}: observation columns must be numeric: {exc}"
        ) from exc
    if not np.isfinite(numeric).all():
        raise protocol.ProtocolError(f"{dataset}: observations contain NaN or infinity")
    if (numeric < 0).any():
        raise protocol.ProtocolError(f"{dataset}: observations contain negative counts")
    return np.ascontiguousarray(numeric)


def _windows(
    signal: np.ndarray, starts: Sequence[int]
) -> Tuple[np.ndarray, np.ndarray]:
    inputs = np.stack(
        [signal[:, start : start + p01.INPUT_LENGTH] for start in starts]
    )
    offset = p01.INPUT_LENGTH
    targets = np.stack(
        [signal[:, start + offset : start + offset + p01.HORIZON] for start in starts]
    )
    return np.ascontiguousarray(inputs), np.ascontiguousarray(targets)


def training_rms(signal: np.ndarray) -> Dict[str, Any]:
    """Return the shared training-only RMS scalar and its exact inputs."""
    values = np.asarray(signal, dtype=np.float64)[
        :, : p01.TRAIN_OBSERVATION_MONTH_COUNT
    ]
    if values.ndim != 2 or values.shape[1] != p01.TRAIN_OBSERVATION_MONTH_COUNT:
        raise protocol.ProtocolError("the training RMS needs 27 observation columns")
    square_sum = float(np.sum(values * values, dtype=np.float64))
    elements = int(values.size)
    return {
        "scale": protocol.t006_protocol.normalization_scale(square_sum, elements),
        "square_sum": square_sum,
        "elements": elements,
        "months": list(p01.TRAIN_OBSERVATION_MONTHS),
    }


def training_masks(signal: np.ndarray) -> Dict[str, np.ndarray]:
    values = np.asarray(signal, dtype=np.float64)[
        :, : p01.TRAIN_OBSERVATION_MONTH_COUNT
    ]
    activity = (values > 0).mean(axis=1).astype(np.float64)
    groups = p01_data.activity_group_masks(activity)
    constant = values.std(axis=1, ddof=0) == 0
    masks: Dict[str, np.ndarray] = {
        f"activity_{name}": np.ascontiguousarray(mask)
        for name, mask in groups.items()
    }
    masks["nonzero_activity_train27"] = np.ascontiguousarray(activity)
    masks["constant_train27"] = np.ascontiguousarray(constant)
    masks["nonconstant_train27"] = np.ascontiguousarray(~constant)
    return masks


def identity(
    dataset: str,
    key_columns: Sequence[str],
    node_keys: np.ndarray,
    source_path: str,
    source_sha256: str,
    *,
    decoded_months: Sequence[str],
) -> Dict[str, Any]:
    return {
        "dataset": dataset,
        "mode": protocol.MODE,
        "model": protocol.MODEL,
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "key_columns": list(key_columns),
        "nodes": int(node_keys.shape[0]),
        "node_keys_sha256": node_keys_sha256(node_keys),
        "source_path": str(source_path),
        "source_sha256": str(source_sha256),
        "decoded_months": list(decoded_months),
        "train_starts": list(protocol.TRAIN_STARTS),
        "validation_starts": list(protocol.VALIDATION_STARTS),
        "test_starts": list(protocol.TEST_STARTS),
    }


@dataclass(frozen=True)
class FitData:
    """Training/validation arrays plus their data identity."""

    arrays: t006_data.FitArrays
    identity: Dict[str, Any]


def load_fit_arrays(
    dataset: str,
    *,
    demand_path: Optional[Path] = None,
) -> FitData:
    """Decode training/validation observations only, in canonical key order."""
    protocol.validate_dataset(dataset)
    path = (
        Path(demand_path)
        if demand_path is not None
        else p01.demand_path(dataset, allow_r1=True)
    )
    key_columns = _key_columns(dataset)
    decoded_months = protocol.FIT_OBSERVATION_MONTHS
    columns = list(key_columns) + list(decoded_months)
    frame = _read_projected_frame(path, columns, dataset)
    keys = _validate_keys(frame, key_columns, dataset)
    signal = _validate_observations(
        frame[list(decoded_months)].to_numpy(), decoded_months, dataset
    )
    order = _canonical_order(keys)
    keys = np.ascontiguousarray(keys[order])
    signal = np.ascontiguousarray(signal[order])
    source_sha = protocol.sha256_file(path)
    train_inputs, train_targets = _windows(signal, protocol.TRAIN_STARTS)
    validation_inputs, validation_targets = _windows(
        signal, protocol.VALIDATION_STARTS
    )
    arrays = t006_data.FitArrays(
        train_inputs=train_inputs,
        train_targets=train_targets,
        validation_inputs=validation_inputs,
        validation_targets=validation_targets,
        preprocessing_values=np.ascontiguousarray(
            signal[:, : p01.TRAIN_OBSERVATION_MONTH_COUNT]
        ),
        node_keys=keys,
        key_columns=tuple(key_columns),
        observation_months=tuple(decoded_months),
        dataset=dataset,
        mode=protocol.MODE,
    )
    arrays.assert_no_test_labels()
    TEST_ACCESS.record_fit_decode(columns, dataset)
    TEST_ACCESS.require("fit", decoded_months)
    return FitData(
        arrays=arrays,
        identity=identity(
            dataset,
            key_columns,
            keys,
            str(path),
            source_sha,
            decoded_months=decoded_months,
        ),
    )


@dataclass(frozen=True)
class ReportData:
    """The four rolling test windows plus the full signal for reporting."""

    test_inputs: np.ndarray
    test_targets: np.ndarray
    signal: np.ndarray
    node_keys: np.ndarray
    key_columns: Tuple[str, ...]
    starts: Tuple[int, ...]
    identity: Dict[str, Any]


def load_report_arrays(
    dataset: str,
    *,
    demand_path: Optional[Path] = None,
) -> ReportData:
    """Build the four test windows; only an admitted report may call this."""
    protocol.validate_dataset(dataset)
    TEST_ACCESS.require("report", p01.MONTHS[protocol.FIT_OBSERVATION_MONTH_COUNT :])
    path = (
        Path(demand_path)
        if demand_path is not None
        else p01.demand_path(dataset, allow_r1=True)
    )
    key_columns = _key_columns(dataset)
    columns = list(key_columns) + list(p01.MONTHS)
    frame = _read_projected_frame(path, columns, dataset)
    keys = _validate_keys(frame, key_columns, dataset)
    signal = _validate_observations(frame[list(p01.MONTHS)].to_numpy(), p01.MONTHS, dataset)
    order = _canonical_order(keys)
    keys = np.ascontiguousarray(keys[order])
    signal = np.ascontiguousarray(signal[order])
    test_inputs, test_targets = _windows(signal, protocol.TEST_STARTS)
    return ReportData(
        test_inputs=test_inputs,
        test_targets=test_targets,
        signal=signal,
        node_keys=keys,
        key_columns=tuple(key_columns),
        starts=protocol.TEST_STARTS,
        identity=identity(
            dataset,
            key_columns,
            keys,
            str(path),
            protocol.sha256_file(path),
            decoded_months=p01.MONTHS,
        ),
    )


def fit_arrays_from_signal(
    dataset: str,
    keys: Sequence[Sequence[int]],
    signal: np.ndarray,
    *,
    source_path: str = "<in-memory fixture>",
    source_sha256: str = "in-memory",
) -> FitData:
    """Build fit arrays from validated 36-month signal arrays (fixtures only)."""
    protocol.validate_dataset(dataset)
    values = np.asarray(signal, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != p01.N_MONTHS:
        raise protocol.ProtocolError("fixture signal must be [N, 36]")
    key_array = np.asarray(keys, dtype=np.int64)
    order = np.lexsort(
        tuple(key_array[:, column] for column in range(key_array.shape[1] - 1, -1, -1))
    )
    key_array = np.ascontiguousarray(key_array[order])
    values = np.ascontiguousarray(values[order])
    keys_tuple = tuple(_key_columns(dataset))
    inputs, targets = _windows(values, protocol.TRAIN_STARTS)
    validation_inputs, validation_targets = _windows(values, protocol.VALIDATION_STARTS)
    arrays = t006_data.FitArrays(
        train_inputs=inputs,
        train_targets=targets,
        validation_inputs=validation_inputs,
        validation_targets=validation_targets,
        preprocessing_values=np.ascontiguousarray(
            values[:, : p01.TRAIN_OBSERVATION_MONTH_COUNT]
        ),
        node_keys=key_array,
        key_columns=keys_tuple,
        observation_months=protocol.FIT_OBSERVATION_MONTHS,
        dataset=dataset,
        mode=protocol.MODE,
    )
    arrays.assert_no_test_labels()
    return FitData(
        arrays=arrays,
        identity=identity(
            dataset,
            keys_tuple,
            key_array,
            source_path,
            source_sha256,
            decoded_months=protocol.FIT_OBSERVATION_MONTHS,
        ),
    )


def report_arrays_from_signal(
    dataset: str,
    keys: Sequence[Sequence[int]],
    signal: np.ndarray,
    *,
    source_path: str = "<in-memory fixture>",
    source_sha256: str = "in-memory",
    arm: bool = False,
) -> ReportData:
    protocol.validate_dataset(dataset)
    if arm:
        TEST_ACCESS.arm("fixture-report")
    else:
        TEST_ACCESS.require("report", p01.MONTHS[protocol.FIT_OBSERVATION_MONTH_COUNT :])
    values = np.asarray(signal, dtype=np.float64)
    key_array = np.asarray(keys, dtype=np.int64)
    order = np.lexsort(
        tuple(key_array[:, column] for column in range(key_array.shape[1] - 1, -1, -1))
    )
    key_array = np.ascontiguousarray(key_array[order])
    values = np.ascontiguousarray(values[order])
    test_inputs, test_targets = _windows(values, protocol.TEST_STARTS)
    return ReportData(
        test_inputs=test_inputs,
        test_targets=test_targets,
        signal=values,
        node_keys=key_array,
        key_columns=tuple(_key_columns(dataset)),
        starts=protocol.TEST_STARTS,
        identity=identity(
            dataset,
            _key_columns(dataset),
            key_array,
            source_path,
            source_sha256,
            decoded_months=p01.MONTHS,
        ),
    )
