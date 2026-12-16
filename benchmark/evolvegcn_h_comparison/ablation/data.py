"""T012 data binding: T007 column-projected fit loader + T008 array contract."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from benchmark.multivariate_time_series.published_graph_comparison import data as t007_data
from benchmark.nograph_baseline import protocol as p01

from .. import data as t008_data
from .. import protocol as t008_protocol
from . import protocol as ab_protocol


@dataclass(frozen=True)
class FitBundle:
    arrays: t008_data.FitArrays
    identity: Dict[str, Any]
    training_rms: Dict[str, Any]
    masks: Dict[str, np.ndarray]
    source_path: str
    source_sha256: str


@dataclass(frozen=True)
class ReportBundle:
    report_arrays: t008_data.ReportArrays
    identity: Dict[str, Any]
    signal: np.ndarray
    source_path: str
    source_sha256: str


@dataclass
class ReportAdapter:
    """Adapter exposing the T008 data surface used by the shared baseline tools."""

    dataset: str
    _fit_arrays: t008_data.FitArrays
    signal: np.ndarray
    report_bundle: ReportBundle

    def fit_arrays(self) -> t008_data.FitArrays:
        return self._fit_arrays

    def report_arrays(self) -> t008_data.ReportArrays:
        return self.report_bundle.report_arrays


def convert_fit_arrays(source: Any, dataset: str) -> t008_data.FitArrays:
    """Build a T008 ``FitArrays`` from a T007 ``FitArrays`` without decoding again."""
    arrays = t008_data.FitArrays(
        train_inputs=np.ascontiguousarray(source.train_inputs, dtype=np.float64),
        train_targets=np.ascontiguousarray(source.train_targets, dtype=np.float64),
        validation_inputs=np.ascontiguousarray(source.validation_inputs, dtype=np.float64),
        validation_targets=np.ascontiguousarray(source.validation_targets, dtype=np.float64),
        preprocessing_values=np.ascontiguousarray(source.preprocessing_values, dtype=np.float64),
        node_keys=np.ascontiguousarray(source.node_keys, dtype=np.int64),
        key_columns=tuple(source.key_columns),
        observation_months=tuple(source.observation_months),
        dataset=dataset,
        mode="count",
    )
    arrays.assert_no_test_labels()
    if np.asarray(arrays.validation_inputs).shape[0] != 1:
        raise t008_protocol.ProtocolError("T012 validation grid must have exactly one window")
    if np.asarray(arrays.train_inputs).shape[0] != 19:
        raise t008_protocol.ProtocolError("T012 training grid must have 19 windows")
    return arrays


def _science_identity(identity: Mapping[str, Any]) -> Dict[str, Any]:
    """Path-independent data identity used by the scientific condition."""
    keys = (
        "dataset",
        "key_columns",
        "nodes",
        "node_keys_sha256",
        "source_sha256",
        "train_starts",
        "validation_starts",
        "test_starts",
    )
    payload = {key: identity.get(key) for key in keys if key in identity}
    payload["windows"] = {"input": 6, "horizon": 3, "train": 19, "validation": 1, "test": 4}
    payload["rms_months"] = 27
    payload["dtype"] = "float64-raw"
    return payload


def data_science_sha256(identity: Mapping[str, Any]) -> str:
    return ab_protocol.content_sha256(_science_identity(identity))


def load_fit_bundle(
    grain: str,
    *,
    demand_path: Optional[Path] = None,
) -> FitBundle:
    ab_protocol.validate_grain(grain)
    fit = t007_data.load_fit_arrays(grain, demand_path=Path(demand_path) if demand_path else None)
    arrays = convert_fit_arrays(fit.arrays, grain)
    if arrays.node_count < t008_protocol.MIN_NODES_EVOLVEGCNH:
        raise t008_protocol.ProtocolError(
            f"T012 EvolveGCN-H needs at least {t008_protocol.MIN_NODES_EVOLVEGCNH} nodes, "
            f"got {arrays.node_count}"
        )
    identity = dict(fit.identity)
    identity["science_sha256"] = data_science_sha256(identity)
    signal27 = np.asarray(arrays.preprocessing_values, dtype=np.float64)
    rms = t007_data.training_rms(signal27)
    masks = {str(k): v for k, v in t007_data.training_masks(signal27).items()}
    return FitBundle(
        arrays=arrays,
        identity=identity,
        training_rms=rms,
        masks=masks,
        source_path=str(identity.get("source_path", "")),
        source_sha256=str(identity.get("source_sha256", "")),
    )


def load_report_bundle(
    grain: str,
    *,
    demand_path: Optional[Path] = None,
) -> ReportBundle:
    ab_protocol.validate_grain(grain)
    report = t007_data.load_report_arrays(grain, demand_path=Path(demand_path) if demand_path else None)
    arrays = t008_data.ReportArrays(
        test_inputs=np.ascontiguousarray(report.test_inputs, dtype=np.float64),
        test_targets=np.ascontiguousarray(report.test_targets, dtype=np.float64),
        starts=tuple(int(v) for v in report.starts),
        node_keys=np.ascontiguousarray(report.node_keys, dtype=np.int64),
    )
    identity = dict(report.identity)
    identity["science_sha256"] = data_science_sha256(identity)
    return ReportBundle(
        report_arrays=arrays,
        identity=identity,
        signal=np.ascontiguousarray(report.signal, dtype=np.float64),
        source_path=str(identity.get("source_path", "")),
        source_sha256=str(identity.get("source_sha256", "")),
    )


def report_adapter(fit_bundle: FitBundle, report_bundle: ReportBundle) -> ReportAdapter:
    return ReportAdapter(
        dataset=fit_bundle.arrays.dataset,
        _fit_arrays=fit_bundle.arrays,
        signal=np.asarray(report_bundle.signal, dtype=np.float64),
        report_bundle=report_bundle,
    )


def verify_report_identity(fit_identity: Mapping[str, Any], report_identity: Mapping[str, Any]) -> None:
    for field in ("dataset", "nodes", "node_keys_sha256", "source_sha256"):
        if fit_identity.get(field) != report_identity.get(field):
            raise ab_protocol.T012Error(
                f"report data identity mismatch on {field}: "
                f"{fit_identity.get(field)!r} != {report_identity.get(field)!r}"
            )
    if tuple(report_identity.get("test_starts", ())) != (24, 25, 26, 27):
        raise ab_protocol.T012Error("T012 test grid must be starts 24-27")
