"""T010 r0/count data projection, canonical grid and test-access guard.

The fit loader decodes only the canonical key columns and the first 30 demand
months (2021-01..2023-06).  Test targets are built only by
:func:`load_report_arrays` after the process-global sentinel has been armed by an
admitted report stage.  Historical test arrays use the same sentinel through
:func:`TestAccessSentinel.require_historical`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from benchmark.multivariate_time_series.temporal import data as t006_data
from benchmark.multivariate_time_series.temporal import protocol as t006_protocol
from benchmark.nograph_baseline import data as p01_data
from benchmark.nograph_baseline import protocol as p01

from . import protocol

__all__ = [
    "FIT_STAGES",
    "TestAccessError",
    "TestAccessSentinel",
    "TEST_ACCESS",
    "FitData",
    "ReportData",
    "load_fit_arrays",
    "load_report_arrays",
    "fit_arrays_from_signal",
    "report_arrays_from_signal",
    "training_rms",
    "training_masks",
    "node_keys_sha256",
    "validate_canonical_grid",
    "require_admission",
]


class TestAccessError(RuntimeError):
    """Raised when a stage tries to decode held-out test evidence too early."""


FIT_STAGES: Tuple[str, ...] = ("preflight", "fit", "resume", "validate")


def node_keys_sha256(key_array: np.ndarray) -> str:
    return p01_data.node_keys_sha256(np.asarray(key_array, dtype=np.int64))


def validate_canonical_grid(
    keys: np.ndarray,
    key_columns: Sequence[str] = ("r0_id", "skill_id"),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Require the exact context-major complete Cartesian key grid."""
    array = np.asarray(keys)
    if array.ndim != 2 or array.shape[1] != 2:
        raise protocol.ProtocolError(f"r0 node keys must be [N, 2], got {array.shape}")
    if not np.equal(array, np.floor(array)).all() or not np.isfinite(array).all():
        raise protocol.ProtocolError("r0 node keys must be finite integers")
    values = np.asarray(array, dtype=np.int64)
    if tuple(key_columns) != ("r0_id", "skill_id"):
        raise protocol.ProtocolError(
            f"r0 key columns must be ['r0_id', 'skill_id'], got {list(key_columns)}"
        )
    contexts = np.unique(values[:, 0])
    skills = np.unique(values[:, 1])
    if contexts.size == 0 or skills.size == 0:
        raise protocol.ProtocolError("r0 key grid is empty")
    expected = np.stack(
        np.meshgrid(contexts, skills, indexing="ij"), axis=-1
    ).reshape(-1, 2)
    if values.shape != expected.shape or not np.array_equal(values, expected):
        raise protocol.ProtocolError(
            "r0 keys are not the complete canonical (r0_id, skill_id) grid in "
            f"context-major, skill-ascending order; got {values.shape[0]} keys "
            f"for {contexts.size} contexts x {skills.size} skills"
        )
    return (
        np.ascontiguousarray(contexts, dtype=np.int64),
        np.ascontiguousarray(skills, dtype=np.int64),
        np.ascontiguousarray(values, dtype=np.int64),
    )


def _validate_observations(
    values: np.ndarray, columns: Sequence[str], label: str
) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 2 or array.shape[1] != len(columns):
        raise protocol.ProtocolError(
            f"{label}: observation projection must be [N, {len(columns)}]"
        )
    try:
        numeric = array.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise protocol.ProtocolError(
            f"{label}: observation columns must be numeric: {exc}"
        ) from exc
    if not np.isfinite(numeric).all():
        raise protocol.ProtocolError(f"{label}: observations contain NaN or infinity")
    if (numeric < 0).any():
        raise protocol.ProtocolError(f"{label}: observations contain negative counts")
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
    """Return the shared training-only RMS scalar computed in float64."""
    values = np.asarray(signal, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != p01.TRAIN_OBSERVATION_MONTH_COUNT:
        raise protocol.ProtocolError(
            "the training RMS needs the 27 canonical training observation columns"
        )
    if not np.isfinite(values).all():
        raise protocol.ProtocolError("training RMS input contains nonfinite values")
    square_sum = float(np.sum(values * values, dtype=np.float64))
    elements = int(values.size)
    return {
        "scale": float(t006_protocol.normalization_scale(square_sum, elements)),
        "square_sum": square_sum,
        "elements": elements,
        "months": list(p01.TRAIN_OBSERVATION_MONTHS),
        "formula": "max(1, sqrt(sum(y^2)/(N*27))) in float64",
    }


def training_masks(signal: np.ndarray) -> Dict[str, np.ndarray]:
    """Fixed training-only activity and constant-node masks."""
    values = np.asarray(signal, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != p01.TRAIN_OBSERVATION_MONTH_COUNT:
        raise protocol.ProtocolError("activity masks need the 27 training months")
    activity = (values > 0).mean(axis=1).astype(np.float64)
    groups = p01_data.activity_group_masks(activity)
    constant = values.std(axis=1, ddof=0) == 0
    return {
        f"activity_{name}": np.ascontiguousarray(mask)
        for name, mask in groups.items()
    } | {
        "nonzero_activity_train27": np.ascontiguousarray(activity),
        "constant_train27": np.ascontiguousarray(constant),
        "nonconstant_train27": np.ascontiguousarray(~constant),
    }


class TestAccessSentinel:
    """Process-global gate for both demand test months and historical arrays.

    Only the stage that has actually checked an admission may call ``arm``.
    Every blocked request is recorded, so a read probe can prove that preflight,
    fit, resume and validate never decoded test material.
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

    @staticmethod
    def _test_months() -> set:
        return set(p01.MONTHS[protocol.FIT_OBSERVATION_MONTH_COUNT :]) | {
            p01.MONTHS[index]
            for start in protocol.TEST_STARTS
            for index in range(start + p01.INPUT_LENGTH, start + p01.INPUT_LENGTH + p01.HORIZON)
        }

    def require(self, stage: str, months: Sequence[str]) -> None:
        requested = set(months)
        test_months = requested & self._test_months()
        if not test_months:
            return
        if self._armed_stage is None:
            record = {
                "stage": stage,
                "months": sorted(test_months),
                "reason": "test observations decoded before report admission",
            }
            self.blocked_attempts.append(record)
            raise TestAccessError(str(record))
        self.decode_log.append(
            {
                "stage": stage,
                "armed_stage": self._armed_stage,
                "months": sorted(test_months),
            }
        )

    def record_fit_decode(
        self, stage: str, columns: Sequence[str], dataset: str = "r0"
    ) -> None:
        self.decode_log.append(
            {
                "stage": stage,
                "dataset": dataset,
                "decoded_columns": list(columns),
                "test_months_decoded": [],
            }
        )

    def require_historical(
        self,
        stage: str,
        admission: Optional[Mapping[str, Any]],
        artifact: str,
    ) -> str:
        """Authorize one historical test-array/report read.

        The admission is an explicit argument rather than global state: a
        preflight function that does not receive one cannot open a test array.
        """
        try:
            admission_id = require_admission(admission)
        except TestAccessError as exc:
            self.blocked_attempts.append(
                {
                    "stage": stage,
                    "artifact": artifact,
                    "reason": str(exc),
                }
            )
            raise
        self.decode_log.append(
            {
                "stage": stage,
                "artifact": artifact,
                "admission_id": admission_id,
                "historical_test_artifact_read": True,
            }
        )
        return admission_id

    def record_nontest_read(self, stage: str, artifact: str) -> None:
        self.decode_log.append(
            {
                "stage": stage,
                "artifact": artifact,
                "historical_test_artifact_read": False,
            }
        )


TEST_ACCESS = TestAccessSentinel()


def require_admission(admission: Optional[Mapping[str, Any]]) -> str:
    if not isinstance(admission, Mapping):
        raise TestAccessError("an explicit passed T010 admission is required")
    if admission.get("status") not in {"pass", "passed"}:
        raise TestAccessError("the T010 admission has not passed")
    admission_id = admission.get("admission_id")
    if not isinstance(admission_id, str) or not admission_id:
        raise TestAccessError("the T010 admission has no admission_id")
    if admission.get("test_observations_used") is True:
        raise TestAccessError("test observations were already used while freezing admission")
    return admission_id


@dataclass(frozen=True)
class FitData:
    arrays: t006_data.FitArrays
    identity: Dict[str, Any]
    scale: float


@dataclass(frozen=True)
class ReportData:
    test_inputs: np.ndarray
    test_targets: np.ndarray
    signal: np.ndarray
    node_keys: np.ndarray
    key_columns: Tuple[str, ...]
    starts: Tuple[int, ...]
    identity: Dict[str, Any]
    scale: float


def _identity(
    *,
    key_columns: Sequence[str],
    keys: np.ndarray,
    source_sha256: str,
    decoded_months: Sequence[str],
    source_path: str,
) -> Dict[str, Any]:
    payload = {
        "dataset": protocol.DATASET,
        "mode": protocol.MODE,
        "model": protocol.MODEL,
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "key_columns": list(key_columns),
        "nodes": int(keys.shape[0]),
        "node_keys_sha256": node_keys_sha256(keys),
        "source_sha256": str(source_sha256),
        "decoded_months": list(decoded_months),
        "train_starts": list(protocol.TRAIN_STARTS),
        "validation_starts": list(protocol.VALIDATION_STARTS),
        "test_starts": list(protocol.TEST_STARTS),
    }
    payload["content_id"] = protocol.content_sha256(payload)
    payload["source_path"] = str(source_path)
    return payload


def _frame_columns(months: Sequence[str]) -> List[str]:
    return ["r0_id", "skill_id", *months]


def _read_frame(path: Path, columns: Sequence[str]) -> Any:
    import pandas as pd

    if not path.is_file():
        raise protocol.ProtocolError(f"r0 demand source does not exist: {path}")
    try:
        return pd.read_parquet(path, columns=list(columns))
    except (OSError, ValueError) as exc:
        raise protocol.ProtocolError(
            f"cannot read r0 demand projection {path}: {exc}"
        ) from exc


def _canonical_arrays(
    frame: Any, months: Sequence[str]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        key_values = np.asarray(frame[["r0_id", "skill_id"]].to_numpy(dtype=np.float64))
    except (KeyError, TypeError, ValueError) as exc:
        raise protocol.ProtocolError(f"r0 key columns are unreadable: {exc}") from exc
    if key_values.ndim != 2 or key_values.shape[1] != 2:
        raise protocol.ProtocolError("r0 key columns must be two-dimensional")
    if not np.isfinite(key_values).all():
        raise protocol.ProtocolError("r0 node keys contain NaN or infinity")
    if not np.equal(key_values, np.floor(key_values)).all():
        raise protocol.ProtocolError("r0 node keys contain non-integer values")
    keys = np.ascontiguousarray(key_values.astype(np.int64))
    if np.unique(keys, axis=0).shape[0] != keys.shape[0]:
        raise protocol.ProtocolError("r0 node identity contains duplicates")
    signal = _validate_observations(frame[list(months)].to_numpy(), months, "r0")
    order = np.lexsort((keys[:, 1], keys[:, 0]))
    keys = np.ascontiguousarray(keys[order])
    signal = np.ascontiguousarray(signal[order])
    validate_canonical_grid(keys, ("r0_id", "skill_id"))
    return keys, signal, keys


def load_fit_arrays(
    *,
    stage: str = "fit",
    demand_path: Optional[Path] = None,
) -> FitData:
    """Decode training/validation observations only, in canonical key order."""
    if stage not in FIT_STAGES:
        raise protocol.ProtocolError(
            f"fit-scope data stage must be one of {list(FIT_STAGES)}, got {stage!r}"
        )
    path = Path(demand_path) if demand_path is not None else p01.demand_path("r0")
    months = protocol.FIT_OBSERVATION_MONTHS
    columns = _frame_columns(months)
    TEST_ACCESS.require(stage, months)
    frame = _read_frame(path, columns)
    keys, signal, _ = _canonical_arrays(frame, months)
    source_sha = protocol.sha256_file(path)
    train_inputs, train_targets = _windows(signal, protocol.TRAIN_STARTS)
    validation_inputs, validation_targets = _windows(signal, protocol.VALIDATION_STARTS)
    preprocessing = np.ascontiguousarray(
        signal[:, : p01.TRAIN_OBSERVATION_MONTH_COUNT]
    )
    arrays = t006_data.FitArrays(
        train_inputs=train_inputs,
        train_targets=train_targets,
        validation_inputs=validation_inputs,
        validation_targets=validation_targets,
        preprocessing_values=preprocessing,
        node_keys=keys,
        key_columns=("r0_id", "skill_id"),
        observation_months=tuple(months),
        dataset=protocol.DATASET,
        mode=protocol.MODE,
    )
    arrays.assert_no_test_labels()
    TEST_ACCESS.record_fit_decode(stage, columns)
    rms = training_rms(preprocessing)
    return FitData(
        arrays=arrays,
        identity=_identity(
            key_columns=("r0_id", "skill_id"),
            keys=keys,
            source_sha256=source_sha,
            decoded_months=months,
            source_path=str(path),
        ),
        scale=float(rms["scale"]),
    )


def load_report_arrays(
    *,
    demand_path: Optional[Path] = None,
    stage: str = "report",
) -> ReportData:
    """Build the four test windows; only an armed admitted stage may call this."""
    TEST_ACCESS.require(stage, p01.MONTHS[protocol.FIT_OBSERVATION_MONTH_COUNT :])
    path = Path(demand_path) if demand_path is not None else p01.demand_path("r0")
    columns = _frame_columns(p01.MONTHS)
    frame = _read_frame(path, columns)
    keys, signal, _ = _canonical_arrays(frame, p01.MONTHS)
    test_inputs, test_targets = _windows(signal, protocol.TEST_STARTS)
    source_sha = protocol.sha256_file(path)
    return ReportData(
        test_inputs=test_inputs,
        test_targets=test_targets,
        signal=signal,
        node_keys=keys,
        key_columns=("r0_id", "skill_id"),
        starts=protocol.TEST_STARTS,
        identity=_identity(
            key_columns=("r0_id", "skill_id"),
            keys=keys,
            source_sha256=source_sha,
            decoded_months=p01.MONTHS,
            source_path=str(path),
        ),
        scale=float(training_rms(signal[:, : p01.TRAIN_OBSERVATION_MONTH_COUNT])["scale"]),
    )


def _fixture_keys(keys: Sequence[Sequence[int]]) -> np.ndarray:
    values = np.asarray(keys, dtype=np.int64)
    if values.ndim != 2 or values.shape[1] != 2:
        raise protocol.ProtocolError("r0 fixture keys must be [N, 2]")
    order = np.lexsort((values[:, 1], values[:, 0]))
    values = np.ascontiguousarray(values[order])
    validate_canonical_grid(values, ("r0_id", "skill_id"))
    return values


def fit_arrays_from_signal(
    keys: Sequence[Sequence[int]],
    signal: np.ndarray,
    *,
    stage: Optional[str] = None,
    source_path: str = "<in-memory fixture>",
    source_sha256: str = "in-memory",
) -> FitData:
    """Build fit arrays from a validated 36-month fixture signal."""
    values = np.asarray(signal, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != p01.N_MONTHS:
        raise protocol.ProtocolError("fixture signal must be [N, 36]")
    if not np.isfinite(values).all() or (values < 0).any():
        raise protocol.ProtocolError("fixture signal must be finite and nonnegative")
    key_array = _fixture_keys(keys)
    if values.shape[0] != key_array.shape[0]:
        raise protocol.ProtocolError("fixture signal nodes differ from fixture keys")
    months = protocol.FIT_OBSERVATION_MONTHS
    assert months == tuple(p01.MONTHS[: protocol.FIT_OBSERVATION_MONTH_COUNT])
    if stage is not None:
        if stage not in FIT_STAGES:
            raise protocol.ProtocolError(f"unsupported fit stage {stage!r}")
        TEST_ACCESS.require(stage, months)
        TEST_ACCESS.record_fit_decode(stage, _frame_columns(months))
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
        key_columns=("r0_id", "skill_id"),
        observation_months=tuple(months),
        dataset=protocol.DATASET,
        mode=protocol.MODE,
    )
    arrays.assert_no_test_labels()
    return FitData(
        arrays=arrays,
        identity=_identity(
            key_columns=("r0_id", "skill_id"),
            keys=key_array,
            source_sha256=source_sha256,
            decoded_months=months,
            source_path=source_path,
        ),
        scale=float(training_rms(arrays.preprocessing_values)["scale"]),
    )


def report_arrays_from_signal(
    keys: Sequence[Sequence[int]],
    signal: np.ndarray,
    *,
    stage: str = "report",
    arm: bool = False,
    source_path: str = "<in-memory fixture>",
    source_sha256: str = "in-memory",
) -> ReportData:
    """Build report arrays from a fixture; unarmed access is rejected and logged."""
    if arm:
        TEST_ACCESS.arm(stage)
    TEST_ACCESS.require(stage, p01.MONTHS[protocol.FIT_OBSERVATION_MONTH_COUNT :])
    values = np.asarray(signal, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != p01.N_MONTHS:
        raise protocol.ProtocolError("fixture signal must be [N, 36]")
    key_array = _fixture_keys(keys)
    if values.shape[0] != key_array.shape[0]:
        raise protocol.ProtocolError("fixture signal nodes differ from fixture keys")
    test_inputs, test_targets = _windows(values, protocol.TEST_STARTS)
    return ReportData(
        test_inputs=test_inputs,
        test_targets=test_targets,
        signal=np.ascontiguousarray(values),
        node_keys=key_array,
        key_columns=("r0_id", "skill_id"),
        starts=protocol.TEST_STARTS,
        identity=_identity(
            key_columns=("r0_id", "skill_id"),
            keys=key_array,
            source_sha256=source_sha256,
            decoded_months=p01.MONTHS,
            source_path=source_path,
        ),
        scale=float(training_rms(values[:, : p01.TRAIN_OBSERVATION_MONTH_COUNT])["scale"]),
    )
