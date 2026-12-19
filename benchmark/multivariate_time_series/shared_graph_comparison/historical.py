"""Read-only T007 r0 history adaptation for T010.

Preflight validates the complete historical matrix, curves, selection,
repetition receipts and prediction inventory without decoding a historical
test array or report.  Report-stage helpers require an explicit passed T010
admission and then verify keys, labels, indices, masks, old scores and the
independent test repeats element by element.  Missing or incompatible evidence
pauses; this module never retrains or substitutes aggregate scores.
"""

from __future__ import annotations

import hashlib
import io
import itertools
import json
import math
import platform
import re
import tarfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from benchmark.nograph_baseline import metrics as p01_metrics
from benchmark.nograph_baseline import protocol as p01

from . import artifacts
from . import data as t010_data
from . import protocol

__all__ = [
    "T007_R0_RUN_ID",
    "T007_SOURCE_COMMIT",
    "T007_SCIENTIFIC_VERSION",
    "HistoricalError",
    "HistoricalCondition",
    "HistoricalAudit",
    "HistoricalReportBundle",
    "HistoricalAnchor",
    "SharedRidgeReference",
    "LastValueReference",
    "historical_conditions",
    "validate_historical_run",
    "archive_reference_for_run",
    "extract_historical_anchor",
    "load_historical_anchor",
    "load_historical_report",
    "persist_historical_report",
    "import_historical_report",
    "last_value",
    "load_frozen_shared_ridge",
    "verify_last_value_reference",
    "summary_array_sha256",
    "report_array_sha256",
]

T007_R0_RUN_ID = "p02-t007-r0-20261212T074123Z"
T007_SOURCE_COMMIT = "70b657aacfa39fd06cb660ea080855057bd32cc3"
T007_SCIENTIFIC_VERSION = "P2-published-graph-L6-H3-v1"
T007_TASK_ID = "P02-T007"
T007_PROTOCOL_VERSION = "P1-count-L6-H3-v3"
T007_NODES = 2335
T007_SOURCE_SHA256 = "fc8ebd497f3100f76bc92078529535055a34c281857d61a8d7bd8034898c6946"
T007_NODE_KEYS_SHA256 = "8928c4f21d4585d4dc79811e72d0c733649fa525ef900fb8db25328d7f9cb6fa"
T007_EXPECTED_SELECTED_ALPHA = 0.5
T007_EXPECTED_SENSITIVITY_ALPHA = 1.0
T007_EXPECTED_EPOCHS = 400
T007_EXPECTED_UPDATES = 7600
T007_ARCHIVE_INDEX = "research/archives/index.md"

_T007_MODEL_SHAPES: Mapping[str, Tuple[int, ...]] = {
    "rnn.weight_ih_l0": (96, 1),
    "rnn.weight_hh_l0": (96, 32),
    "rnn.bias_ih_l0": (96,),
    "rnn.bias_hh_l0": (96,),
    "head.weight": (3, 32),
    "head.bias": (3,),
}
_T007_MODEL_PARAMETERS = 3459
_T007_TOLERANCE_BY_DEVICE = {"cpu": 1e-6, "cuda": 1e-4}
_MISSING = object()
_HISTORICAL_REPORT_KEYS = (
    "self",
    "published",
    "shuffled",
)


class HistoricalError(protocol.ProtocolError):
    """A missing or incompatible historical input pauses reported judgments."""

    def __init__(
        self,
        message: str,
        *,
        problems: Optional[Sequence[str]] = None,
        missing: Optional[Sequence[str]] = None,
        comparisons: Optional[Sequence[Mapping[str, Any]]] = None,
        archive_reference: Optional[Mapping[str, Any]] = None,
        test_arrays_decoded: bool = False,
    ):
        super().__init__(message)
        self.problems = list(problems or [])
        self.missing = list(missing or [])
        self.comparisons = list(comparisons or [])
        self.archive_reference = dict(archive_reference or {})
        self.receipt = {
            "status": "paused",
            "kind": "t010-historical-preflight",
            "reason": "historical_identity_or_missing_evidence",
            "message": message,
            "problems": self.problems,
            "missing": self.missing,
            "comparisons": self.comparisons,
            "archive_index": self.archive_reference,
            "no_historical_retraining": True,
            "no_aggregate_substitution": True,
            "test_arrays_decoded": bool(test_arrays_decoded),
        }


def _now() -> str:
    return artifacts.now()


def _read_bytes(path: Path) -> bytes:
    return Path(path).read_bytes()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def summary_array_sha256(array: np.ndarray) -> str:
    """T007 selection/records digest: shape, NUL, contiguous little-endian bytes."""
    import hashlib as _hashlib

    values = np.ascontiguousarray(np.asarray(array), dtype="<f8")
    digest = _hashlib.sha256()
    digest.update(str(tuple(values.shape)).encode("ascii"))
    digest.update(b"\0")
    digest.update(values.tobytes(order="C"))
    return digest.hexdigest()


def report_array_sha256(array: np.ndarray) -> str:
    """T007 report digest: dtype string, shape, NUL, C-order bytes."""
    import hashlib as _hashlib

    values = np.ascontiguousarray(np.asarray(array))
    digest = _hashlib.sha256()
    digest.update(str(values.dtype).encode("ascii"))
    digest.update(str(tuple(values.shape)).encode("ascii"))
    digest.update(b"\0")
    digest.update(values.tobytes(order="C"))
    return digest.hexdigest()


def _state_array(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.ascontiguousarray(np.asarray(value))


def model_state_digest(state: Mapping[str, Any]) -> str:
    """Portable parameter-name/dtype/shape/tensor-byte digest."""
    digest = hashlib.sha256()
    for name in sorted(state):
        value = _state_array(state[name])
        if value.dtype.byteorder == ">":
            value = value.astype(value.dtype.newbyteorder("<"))
        digest.update(str(name).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(b"\0")
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(b"\0")
        digest.update(value.tobytes(order="C"))
        digest.update(b"\0")
    return digest.hexdigest()


def _validate_model_state(state: Any, label: str) -> Dict[str, np.ndarray]:
    if not isinstance(state, Mapping):
        raise HistoricalError(f"{label}: model_state must be a mapping")
    names = set(state)
    expected = set(_T007_MODEL_SHAPES)
    if names != expected:
        raise HistoricalError(
            f"{label}: model parameters differ: missing={sorted(expected - names)} "
            f"extra={sorted(names - expected)}"
        )
    result: Dict[str, np.ndarray] = {}
    total = 0
    for name, shape in _T007_MODEL_SHAPES.items():
        value = _state_array(state[name])
        if tuple(value.shape) != shape:
            raise HistoricalError(
                f"{label}: parameter {name} shape {value.shape} != {shape}"
            )
        if not np.isfinite(value).all():
            raise HistoricalError(f"{label}: parameter {name} contains nonfinite values")
        result[name] = value
        total += int(value.size)
    if total != _T007_MODEL_PARAMETERS:
        raise HistoricalError(
            f"{label}: parameter count {total} != {_T007_MODEL_PARAMETERS}"
        )
    return result


def _close(left: Any, right: Any, *, abs_tol: float = 1e-9, rel_tol: float = 1e-9) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, (int, float, np.number)) and isinstance(
        right, (int, float, np.number)
    ):
        a = float(left)
        b = float(right)
        if not (math.isfinite(a) and math.isfinite(b)):
            return math.isnan(a) and math.isnan(b)
        return math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol)
    return left == right


def _deep_numeric_difference(
    expected: Any,
    actual: Any,
    prefix: str = "",
    *,
    rel_tol: float = 1e-9,
    abs_tol: float = 1e-8,
    limit: int = 20,
) -> List[str]:
    """Return field-level numeric differences (empty means equal)."""
    found: List[str] = []

    def walk(left: Any, right: Any, path: str) -> None:
        if len(found) >= limit:
            return
        if isinstance(left, Mapping) and isinstance(right, Mapping):
            if set(left) != set(right):
                found.append(
                    f"{path}: keys differ missing={sorted(set(left) - set(right))[:8]} "
                    f"extra={sorted(set(right) - set(left))[:8]}"
                )
                return
            for key in left:
                walk(left[key], right[key], f"{path}.{key}" if path else str(key))
            return
        if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
            if len(left) != len(right):
                found.append(f"{path}: lengths {len(left)} != {len(right)}")
                return
            for index, (a, b) in enumerate(zip(left, right)):
                walk(a, b, f"{path}[{index}]")
            return
        if isinstance(left, (int, float, bool, np.number)) and isinstance(
            right, (int, float, bool, np.number)
        ):
            if not _close(left, right, abs_tol=abs_tol, rel_tol=rel_tol):
                found.append(f"{path}: saved {right!r} != recomputed {left!r}")
            return
        if left != right:
            found.append(f"{path}: saved {str(right)[:120]!r} != recomputed {str(left)[:120]!r}")

    walk(expected, actual, prefix)
    return found


# ---------------------------------------------------------------------------
# exact T007 condition matrix (read-only historical format)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HistoricalCondition:
    method: str
    alpha: float
    model_seed: int
    repeat: str
    graph_seed: Optional[int] = None

    def validate(self) -> "HistoricalCondition":
        if self.method not in {"self", "published", "shuffled"}:
            raise HistoricalError(f"unsupported historical T007 method {self.method!r}")
        if self.alpha not in {0.0, 0.5, 1.0}:
            raise HistoricalError(f"unsupported historical alpha {self.alpha!r}")
        if self.method == "self" and self.alpha != 0.0:
            raise HistoricalError("T007 self branch has alpha 0 only")
        if self.method in {"published", "shuffled"} and self.alpha not in {0.5, 1.0}:
            raise HistoricalError("T007 graph alpha is 0.5 or 1")
        if self.model_seed not in {0, 1, 2} or self.repeat not in {"a", "b"}:
            raise HistoricalError("historical seed/repeat is outside the T007 matrix")
        if self.method == "shuffled":
            if self.graph_seed not in {0, 1, 2}:
                raise HistoricalError("historical shuffled graph seed must be 0,1,2")
        elif self.graph_seed is not None:
            raise HistoricalError("only shuffled historical controls have a graph seed")
        return self

    def identity_payload(self) -> Dict[str, Any]:
        return {
            "scientific_version": T007_SCIENTIFIC_VERSION,
            "dataset": "r0",
            "mode": protocol.MODE,
            "model": protocol.MODEL,
            "method": self.method,
            "alpha": float(self.alpha),
            "model_seed": int(self.model_seed),
            "graph_seed": self.graph_seed,
            "repeat": self.repeat,
            "learning_rate": protocol.LEARNING_RATE,
            "epochs": protocol.EPOCHS,
            "updates": protocol.UPDATES,
            "hidden_size": protocol.HIDDEN_SIZE,
            "layers": protocol.LAYERS,
            "grad_clip_norm": protocol.GRAD_CLIP_NORM,
            "input_length": protocol.INPUT_LENGTH,
            "horizon": protocol.HORIZON,
            "train_starts": list(protocol.TRAIN_STARTS),
            "validation_starts": list(protocol.VALIDATION_STARTS),
            "test_starts": list(protocol.TEST_STARTS),
            "train_observation_months": list(protocol.TRAIN_OBSERVATION_MONTHS),
        }

    def condition_id(self) -> str:
        return protocol.content_sha256(self.identity_payload())

    def slug(self) -> str:
        graph = f"-g{self.graph_seed}" if self.graph_seed is not None else ""
        return (
            f"r0-{self.method}{graph}-a{self.alpha:g}-s{self.model_seed}-{self.repeat}"
        )

    def predict_key(self) -> str:
        graph = f"-g{self.graph_seed}" if self.graph_seed is not None else ""
        return f"{self.method}-a{self.alpha:g}-s{self.model_seed}{graph}"

    def npz_key(self) -> str:
        return ("repeat-b-" if self.repeat == "b" else "") + self.predict_key()


def historical_conditions() -> List[HistoricalCondition]:
    """Enumerate the complete 27 a + 27 b historical T007 r0 controls."""
    result: List[HistoricalCondition] = []
    for seed in protocol.MODEL_SEEDS:
        for repeat in protocol.REPEAT_ROLES:
            result.append(HistoricalCondition("self", 0.0, seed, repeat))
            for alpha in protocol.FUSION_ALPHAS:
                result.append(HistoricalCondition("published", alpha, seed, repeat))
                for graph_seed in protocol.SHUFFLE_SEEDS:
                    result.append(
                        HistoricalCondition("shuffled", alpha, seed, repeat, graph_seed)
                    )
    for condition in result:
        condition.validate()
    if len(result) != 54:
        raise HistoricalError("T007 historical matrix must have 54 conditions")
    return result


def _historical_by_slug() -> Dict[str, HistoricalCondition]:
    return {condition.slug(): condition for condition in historical_conditions()}


# ---------------------------------------------------------------------------
# archive recovery pointer
# ---------------------------------------------------------------------------


def archive_reference_for_run(
    run_id: str = T007_R0_RUN_ID, *, repo_root: Optional[Path] = None
) -> Dict[str, Any]:
    """Locate the recovery entry in research/archives/index.md without guessing."""
    root = Path(repo_root) if repo_root is not None else protocol.REPO_ROOT
    index_path = root / T007_ARCHIVE_INDEX
    reference: Dict[str, Any] = {
        "index_path": T007_ARCHIVE_INDEX,
        "run_id": run_id,
        "found": False,
        "recovery_location": None,
        "note": (
            "missing historical evidence is restored from this archived location; "
            "do not retrain or substitute aggregate scores"
        ),
    }
    if not index_path.is_file():
        reference["note"] = "archive index is missing; recovery location unresolved"
        return reference
    lines = index_path.read_text(encoding="utf-8").splitlines()
    needle = f"../runs/{run_id}/summary.md"
    for index, line in enumerate(lines):
        if needle not in line:
            continue
        heading = None
        for previous in range(index - 1, -1, -1):
            if lines[previous].startswith("#"):
                heading = lines[previous].lstrip("#").strip()
                break
        reference.update(
            {
                "found": True,
                "line": index + 1,
                "heading": heading,
                "entry": line.strip(),
                "run_summary": f"research/runs/{run_id}/summary.md",
                "recovery_location": (
                    f"research/runs/{run_id}/ (see {T007_ARCHIVE_INDEX} line {index + 1})"
                ),
                "recovery_marker": heading,
            }
        )
        return reference
    return reference


# ---------------------------------------------------------------------------
# small collector
# ---------------------------------------------------------------------------


class _Findings:
    def __init__(self, archive_reference: Mapping[str, Any]):
        self.archive_reference = dict(archive_reference)
        self.problems: List[str] = []
        self.missing: List[str] = []
        self.comparisons: List[Dict[str, Any]] = []
        self.warnings: List[str] = []

    def compare(
        self,
        field_name: str,
        historical: Any,
        t010: Any,
        *,
        evidence: str,
        equal: Optional[bool] = None,
    ) -> bool:
        match = bool(historical == t010) if equal is None else bool(equal)
        self.comparisons.append(
            {
                "field": field_name,
                "historical": historical,
                "t010": t010,
                "match": match,
                "evidence": evidence,
                "difference": None if match else {"historical": historical, "t010": t010},
            }
        )
        if not match:
            self.problems.append(
                f"{field_name}: historical {historical!r} != T010 {t010!r} ({evidence})"
            )
        return match

    def require(self, condition: bool, message: str) -> bool:
        if not condition:
            self.problems.append(message)
        return bool(condition)

    def missing_file(self, path: Path, label: str) -> None:
        self.missing.append(f"{label}: {path}")

    def raise_if_failed(
        self, scope: str, *, test_arrays_decoded: bool = False
    ) -> None:
        if self.problems or self.missing:
            message = f"{scope} paused: " + "; ".join(
                (self.problems[:8] + self.missing[:8])
            )
            raise HistoricalError(
                message,
                problems=self.problems,
                missing=self.missing,
                comparisons=self.comparisons,
                archive_reference=self.archive_reference,
                test_arrays_decoded=test_arrays_decoded,
            )


# ---------------------------------------------------------------------------
# historical validation/preflight (no test array decoding)
# ---------------------------------------------------------------------------


@dataclass
class HistoricalAudit:
    run_dir: Path
    run_id: str
    run: Dict[str, Any]
    preflight: Dict[str, Any]
    manifest: Dict[str, Any]
    records: Dict[str, Any]
    admission: Dict[str, Any]
    selection: Dict[str, Any]
    comparisons: List[Dict[str, Any]]
    selection_scores: Dict[str, Any]
    warnings: List[str]
    manifest_warnings: List[str]
    fit_checks: List[Dict[str, Any]]
    checkpoint_audits: Dict[str, Dict[str, Any]]
    node_keys: np.ndarray
    validation_targets: np.ndarray
    validation_predictions: Dict[str, np.ndarray]
    validation_prediction_sha256: Dict[str, str]
    archive_reference: Dict[str, Any]

    def __post_init__(self) -> None:
        self.conditions = {condition.slug(): condition for condition in historical_conditions()}
        self.record_by_slug = {
            _slug_of_record(record): record
            for record in [*self.records.get("a", []), *self.records.get("b", [])]
        }

    def condition(self, slug: str) -> HistoricalCondition:
        if slug not in self.conditions:
            raise HistoricalError(f"{slug!r} is not a historical T007 condition")
        return self.conditions[slug]

    def summary(self, slug: str) -> Dict[str, Any]:
        return self.record_by_slug[slug]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "status": "pass",
            "kind": "t010-historical-preflight",
            "run_id": self.run_id,
            "run_dir": str(self.run_dir),
            "manifest_sha256": protocol.sha256_file(self.run_dir / "manifest.json"),
            "selected_alpha": self.selection["selected_alpha"],
            "sensitivity_alpha": self.selection["sensitivity_alpha"],
            "conditions": len(self.conditions),
            "selection_scores": self.selection_scores,
            "comparisons": self.comparisons,
            "warnings": self.warnings,
            "manifest_warnings": self.manifest_warnings,
            "fit_checks": self.fit_checks,
            "checkpoint_audits": self.checkpoint_audits,
            "validation_prediction_sha256": self.validation_prediction_sha256,
            "archive_index": self.archive_reference,
            "test_arrays_decoded": False,
            "historical_retraining_performed": False,
            "aggregate_substitution_used": False,
        }


def _slug_of_record(record: Mapping[str, Any]) -> str:
    graph = record.get("graph_seed")
    graph_text = f"-g{int(graph)}" if graph is not None else ""
    return (
        f"{record.get('dataset', 'r0')}-{record['method']}{graph_text}-"
        f"a{float(record['alpha']):g}-s{int(record['model_seed'])}-{record['repeat']}"
    )


# ---------------------------------------------------------------------------
# preflight validation
# ---------------------------------------------------------------------------


def _load_validation_bundle(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    t010_data.TEST_ACCESS.record_nontest_read("historical-preflight", str(path))
    try:
        with np.load(path, allow_pickle=False) as bundle:
            names = set(bundle.files)
            if not {"prediction", "targets"}.issubset(names):
                raise HistoricalError(
                    f"{path}: validation prediction bundle must contain prediction and targets"
                )
            prediction = np.asarray(bundle["prediction"], dtype=np.float64)
            targets = np.asarray(bundle["targets"], dtype=np.float64)
    except (OSError, ValueError, KeyError) as exc:
        raise HistoricalError(f"cannot decode historical validation bundle {path}: {exc}") from exc
    if not np.isfinite(prediction).all() or not np.isfinite(targets).all():
        raise HistoricalError(f"{path}: validation prediction or targets contain nonfinite values")
    return prediction, targets


def _load_torch_checkpoint(path: Path) -> Dict[str, Any]:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - runtime environment guard
        raise HistoricalError(
            "historical checkpoint validation requires PyTorch for CPU map_location load"
        ) from exc
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, ValueError) as exc:
        raise HistoricalError(f"cannot load historical checkpoint {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise HistoricalError(f"historical checkpoint {path} is not an object")
    return payload


def _check_manifest_and_files(
    root: Path,
    manifest: Mapping[str, Any],
    findings: _Findings,
    required_paths: Sequence[str],
) -> Tuple[List[str], List[str]]:
    manifest_warnings: List[str] = []
    files = manifest.get("files")
    if not isinstance(files, Mapping):
        findings.problems.append("T007 manifest has no files object")
        return manifest_warnings, []
    manifest_id = manifest.get("manifest_id")
    body = {key: value for key, value in manifest.items() if key != "manifest_id"}
    findings.compare(
        "manifest_id",
        manifest_id,
        protocol.content_sha256(body),
        evidence="manifest.json",
        equal=bool(manifest_id == protocol.content_sha256(body)),
    )
    findings.require(
        manifest.get("kind") == "t007-manifest",
        f"T007 manifest kind is {manifest.get('kind')!r}",
    )
    findings.require(
        manifest.get("scientific_version") == T007_SCIENTIFIC_VERSION,
        "T007 manifest scientific version differs",
    )
    critical = set(required_paths) - {"manifest.json"}
    for relative in sorted(critical):
        if relative not in files:
            findings.problems.append(f"T007 manifest omits required file {relative}")
    for relative, expected in files.items():
        target = root / relative
        is_critical = relative in critical or relative.startswith(
            ("fits/", "validation/", "report/", "graph/")
        )
        if not target.is_file():
            if is_critical:
                findings.problems.append(f"manifest file is missing: {relative}")
            else:
                manifest_warnings.append(f"manifest lists missing non-critical file: {relative}")
            continue
        actual = protocol.sha256_file(target)
        if actual != expected:
            if is_critical:
                findings.problems.append(
                    f"manifest digest differs for required file {relative}: "
                    f"expected {expected}, got {actual}"
                )
            else:
                manifest_warnings.append(
                    f"manifest digest differs for mutable bookkeeping file {relative}"
                )
    return manifest_warnings, sorted(files)


def _parse_source_files(path: Path, findings: _Findings) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    entries: List[Tuple[str, str]] = []
    problems: List[str] = []
    for line_number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2 or not re.fullmatch(r"[0-9a-f]{40}", parts[0]):
            problems.append(f"source-files.txt line {line_number} has an invalid format")
            continue
        digest, relative = parts
        if relative.startswith("/") or any(part == ".." for part in Path(relative).parts):
            problems.append(f"source-files.txt line {line_number} has a path traversal")
            continue
        entries.append((digest, relative))
    for problem in problems:
        findings.problems.append(problem)
    relative_paths = {relative for _, relative in entries}
    required_modules = {
        "benchmark/multivariate_time_series/published_graph_comparison/model.py",
        "benchmark/multivariate_time_series/published_graph_comparison/engine.py",
        "benchmark/multivariate_time_series/published_graph_comparison/data.py",
        "benchmark/multivariate_time_series/published_graph_comparison/protocol.py",
    }
    missing_modules = sorted(required_modules - relative_paths)
    if missing_modules:
        findings.problems.append(
            f"T007 source-files.txt omits required runtime modules: {missing_modules}"
        )
    digest = protocol.content_sha256(
        {"scope": "T007 source-commit file list", "entries": entries}
    )
    findings.comparisons.append(
        {
            "field": "source-files.txt",
            "historical": {
                "entries": len(entries),
                "digest": digest,
                "contains_required_runtime_modules": not missing_modules,
            },
            "t010": "source-commit-derived runtime source list",
            "match": not problems and not missing_modules,
            "evidence": "source-files.txt",
            "difference": None if not problems and not missing_modules else {"problems": problems + missing_modules},
        }
    )
    return {
        "entries": len(entries),
        "digest": digest,
        "paths": sorted(relative_paths),
        "required_runtime_modules_present": not missing_modules,
    }


def _recompute_t007_selection(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    indexed: Dict[Tuple[str, float, int, Optional[int], str], Mapping[str, Any]] = {}
    for record in records:
        key = (
            str(record["method"]),
            float(record["alpha"]),
            int(record["model_seed"]),
            None if record.get("graph_seed") is None else int(record["graph_seed"]),
            str(record["repeat"]),
        )
        if key in indexed:
            raise HistoricalError(f"T007 validation records repeat condition {key}")
        indexed[key] = record
    scores: List[Dict[str, Any]] = []
    table: Dict[str, Any] = {}
    for alpha in protocol.FUSION_ALPHAS:
        seed_scores: List[float] = []
        for seed in protocol.MODEL_SEEDS:
            published = indexed.get(("published", float(alpha), seed, None, "a"))
            if published is None:
                raise HistoricalError(f"historical selection lacks published alpha={alpha} seed={seed}")
            shuffled_values = []
            for graph_seed in protocol.SHUFFLE_SEEDS:
                record = indexed.get(("shuffled", float(alpha), seed, graph_seed, "a"))
                if record is None:
                    raise HistoricalError(
                        "historical selection lacks shuffled "
                        f"alpha={alpha} seed={seed} graph={graph_seed}"
                    )
                shuffled_values.append(float(record["best"]["validation_MSE"]))
            published_value = float(published["best"]["validation_MSE"])
            shuffled_mean = float(np.mean(shuffled_values))
            combined = (published_value + shuffled_mean) / 2.0
            seed_scores.append(combined)
            table[f"alpha={alpha}:seed={seed}"] = {
                "published": published_value,
                "shuffled": shuffled_values,
                "shuffled_mean": shuffled_mean,
                "combined": combined,
            }
        scores.append(
            {
                "alpha": float(alpha),
                "score": float(np.mean(seed_scores)),
                "seed_scores": seed_scores,
            }
        )
    winner = min(scores, key=lambda item: (item["score"], item["alpha"]))
    return {
        "rule": (
            "T007: per model seed mean three shuffled validation MSEs, average "
            "equally with published, average across seeds; lowest wins; exact tie smaller alpha"
        ),
        "table": table,
        "scores": scores,
        "selected_alpha": float(winner["alpha"]),
        "selected_score": float(winner["score"]),
        "sensitivity_alpha": float(
            next(item["alpha"] for item in scores if item["alpha"] != winner["alpha"])
        ),
        "sensitivity_score": float(
            next(item["score"] for item in scores if item["alpha"] != winner["alpha"])
        ),
        "b_used": False,
    }


def validate_historical_run(
    run_dir: Optional[Path] = None,
    *,
    verify_manifest: bool = True,
    read_checkpoints: bool = True,
    expected_nodes: Optional[int] = None,
    expected_node_keys_sha256: Optional[str] = None,
    expected_source_sha256: Optional[str] = None,
) -> HistoricalAudit:
    """Verify the complete T007 r0 historical controls without test decoding.

    This is the chapter-2 preflight adapter: it reads only metadata, validation
    predictions and validation checkpoint histories.  The report arrays and
    report itself are listed as manifest inventory entries but never decoded.
    """
    root = (
        Path(run_dir)
        if run_dir is not None
        else protocol.REPO_ROOT / "research" / "runs" / T007_R0_RUN_ID
    ).resolve()
    archive_reference = archive_reference_for_run()
    findings = _Findings(archive_reference)
    expected_nodes = T007_NODES if expected_nodes is None else int(expected_nodes)
    expected_node_keys_sha256 = (
        T007_NODE_KEYS_SHA256
        if expected_node_keys_sha256 is None
        else str(expected_node_keys_sha256)
    )
    expected_source_sha256 = (
        T007_SOURCE_SHA256
        if expected_source_sha256 is None
        else str(expected_source_sha256)
    )
    conditions = historical_conditions()
    by_slug = _historical_by_slug()
    base_paths = [
        "run.json",
        "preflight.json",
        "manifest.json",
        "source-commit.txt",
        "source-files.txt",
        "validation/records.json",
        "validation/admission.json",
        "graph/r0.json",
        "graph/r0-masks.json",
        "graph/r0-inputs.npz",
    ]
    fit_suffixes = ("summary.json", "last.pt", "validation-prediction.npz")
    for condition in conditions:
        for suffix in fit_suffixes:
            base_paths.append(f"fits/{condition.slug()}/{suffix}")
    for relative in base_paths:
        if not (root / relative).is_file():
            findings.missing_file(root / relative, relative)
    if findings.missing:
        findings.raise_if_failed("historical T007 preflight")
    run = artifacts.read_json(root / "run.json")
    preflight = artifacts.read_json(root / "preflight.json")
    manifest = artifacts.read_json(root / "manifest.json")
    records = artifacts.read_json(root / "validation/records.json")
    admission = artifacts.read_json(root / "validation/admission.json")
    source_commit = (root / "source-commit.txt").read_text(encoding="utf-8").strip()
    source_files = _parse_source_files(root / "source-files.txt", findings)

    # -- source, run and preflight identity ------------------------------
    findings.compare("source_commit", source_commit, T007_SOURCE_COMMIT, evidence="source-commit.txt")
    findings.compare("run.kind", run.get("kind"), "t007-run", evidence="run.json")
    findings.compare("run.purpose", run.get("purpose"), "formal", evidence="run.json")
    findings.compare("run.run_id", run.get("run_id"), T007_R0_RUN_ID, evidence="run.json")
    findings.compare("run.scientific_version", run.get("scientific_version"), T007_SCIENTIFIC_VERSION, evidence="run.json")
    findings.compare("run.task_id", run.get("task_id"), T007_TASK_ID, evidence="run.json")
    findings.compare("run.dataset", run.get("dataset"), "r0", evidence="run.json")
    expected_docs = [
        {
            "path": "research/phases/P02/t007-published-graph-protocol.md",
            "sha256": protocol.PROTOCOL_DOCUMENT_SHA256[
                "research/phases/P02/t007-published-graph-protocol.md"
            ],
        },
        {
            "path": "research/phases/P02/protocol.md",
            "sha256": protocol.PROTOCOL_DOCUMENT_SHA256["research/phases/P02/protocol.md"],
        },
        {
            "path": "research/phases/P01/protocol.md",
            "sha256": protocol.PROTOCOL_DOCUMENT_SHA256["research/phases/P01/protocol.md"],
        },
    ]
    findings.compare(
        "run.protocol.documents",
        (run.get("protocol") or {}).get("documents"),
        expected_docs,
        evidence="run.json",
    )

    data = run.get("data") or {}
    data_expected = {
        "dataset": "r0",
        "mode": "count",
        "model": "GRU",
        "scientific_version": T007_SCIENTIFIC_VERSION,
        "key_columns": ["r0_id", "skill_id"],
        "nodes": expected_nodes,
        "node_keys_sha256": expected_node_keys_sha256,
        "source_sha256": expected_source_sha256,
        "decoded_months": list(protocol.FIT_OBSERVATION_MONTHS),
        "train_starts": list(protocol.TRAIN_STARTS),
        "validation_starts": list(protocol.VALIDATION_STARTS),
        "test_starts": list(protocol.TEST_STARTS),
    }
    for field_name, expected in data_expected.items():
        findings.compare(
            f"data.{field_name}", data.get(field_name), expected, evidence="run.json:data"
        )
    settings = run.get("settings") or {}
    settings_expected = {
        "hidden_size": protocol.HIDDEN_SIZE,
        "layers": protocol.LAYERS,
        "node_chunk": protocol.NODE_CHUNK,
        "dtype": "float32",
        "tf32": False,
        "deterministic_algorithms": True,
        "cudnn_deterministic": True,
        "epoch_override": None,
        "threads": 1,
    }
    for field_name, expected in settings_expected.items():
        findings.compare(
            f"settings.{field_name}",
            settings.get(field_name),
            expected,
            evidence="run.json:settings",
        )
    # Explicit records for the non-JSON scientific conventions inherited from
    # the frozen T007 source and protocol.  They are bound to the pinned source
    # list/protocol instead of being invented as if old summaries had fields
    # they never contained.
    initialization_binding = {
        "rule": "T007 default CPU GRU(1,32)+linear-head initialization, transferred to the run device",
        "model_seeds": [0, 1, 2],
        "paired_model_seed_across_conditions_and_repeats": True,
        "source_commit": source_commit,
        "required_runtime_modules_listed": bool(
            source_files.get("required_runtime_modules_present")
        ),
    }
    init_ok = bool(
        source_files.get("required_runtime_modules_present")
        and source_commit == T007_SOURCE_COMMIT
        and settings.get("hidden_size") == protocol.HIDDEN_SIZE
        and settings.get("layers") == protocol.LAYERS
    )
    findings.comparisons.append(
        {
            "field": "initialization_rule",
            "historical": initialization_binding,
            "t010": {
                "rule": "each new trajectory uses the T007 default initialization from its paired model seed",
                "model_seeds": [0, 1, 2],
                "new_trajectory_initialization_digest_verified_by_later_stage": True,
            },
            "match": init_ok,
            "evidence": "source-commit.txt + source-files.txt + records.condition",
            "difference": None if init_ok else {"reason": "source/model binding differs"},
        }
    )
    if not init_ok:
        findings.problems.append("historical initialization-rule source binding differs from T010")
    optimizer_binding = {
        "optimizer": "Adam",
        "learning_rate": protocol.LEARNING_RATE,
        "betas": list(protocol.ADAM_BETAS),
        "eps": protocol.ADAM_EPS,
        "weight_decay": protocol.WEIGHT_DECAY,
        "amsgrad": protocol.AMSGRAD,
        "grad_clip_norm": protocol.GRAD_CLIP_NORM,
        "epochs": protocol.EPOCHS,
        "updates_per_epoch": protocol.UPDATES_PER_EPOCH,
        "updates": protocol.UPDATES,
        "protocol_document_sha256": protocol.PROTOCOL_DOCUMENT_SHA256[
            "research/phases/P02/t007-published-graph-protocol.md"
        ],
    }
    optimizer_ok = bool(
        all(
            record.get("condition", {}).get("learning_rate") == protocol.LEARNING_RATE
            and record.get("condition", {}).get("grad_clip_norm") == protocol.GRAD_CLIP_NORM
            and record.get("condition", {}).get("epochs") == protocol.EPOCHS
            and record.get("condition", {}).get("updates") == protocol.UPDATES
            for record in [*(records.get("a") or []), *(records.get("b") or [])]
        )
        and source_commit == T007_SOURCE_COMMIT
    )
    findings.comparisons.append(
        {
            "field": "optimizer_settings",
            "historical": optimizer_binding,
            "t010": dict(optimizer_binding),
            "match": optimizer_ok,
            "evidence": "T007 protocol document + every record.condition",
            "difference": None if optimizer_ok else {"reason": "optimizer/record binding differs"},
        }
    )
    if not optimizer_ok:
        findings.problems.append("historical optimizer setting binding differs from T010")

    findings.require(
        settings.get("device") in {"cuda", "cpu"},
        "historical run has an unknown device",
    )
    original_device = str(settings.get("device"))
    tolerance = _T007_TOLERANCE_BY_DEVICE.get(original_device)
    if tolerance is None:
        findings.problems.append(f"no T007 tolerance exists for historical device {original_device!r}")

    findings.compare("preflight.kind", preflight.get("kind"), "t007-preflight", evidence="preflight.json")
    findings.compare("preflight.status", preflight.get("status"), "pass", evidence="preflight.json")
    findings.compare("preflight.dataset", preflight.get("dataset"), "r0", evidence="preflight.json")
    findings.compare("preflight.run_id", preflight.get("run_id"), T007_R0_RUN_ID, evidence="preflight.json")
    findings.compare("preflight.scientific_version", preflight.get("scientific_version"), T007_SCIENTIFIC_VERSION, evidence="preflight.json")
    findings.require(preflight.get("data_identity") == data, "preflight data identity differs from run.json")
    findings.require(preflight.get("settings") == settings, "preflight settings differ from run.json")
    findings.require(preflight.get("graph_identity") == run.get("graph"), "preflight graph identity differs from run.json")
    findings.require((preflight.get("checks") or {}).get("status") == "pass", "preflight checks status is not pass")
    data_check = (preflight.get("checks") or {}).get("data") or {}
    findings.require(data_check.get("pass") is True, "T007 preflight data check did not pass")
    findings.compare(
        "preflight.test_month_count_decoded",
        data_check.get("test_month_count_decoded"),
        0,
        evidence="preflight.json:checks.data",
    )
    findings.require(data_check.get("fit_arrays_asserted_no_test_labels") is True, "historical fit arrays were not guarded")
    training_rms = data_check.get("training_rms") or {}
    if not isinstance(training_rms, Mapping) or "scale" not in training_rms:
        findings.problems.append("T007 preflight has no training RMS record")
        training_rms = {"scale": None}
    expected_scale = float(training_rms.get("scale")) if training_rms.get("scale") is not None else None
    findings.compare(
        "training_rms.scale_source_identity",
        training_rms.get("months"),
        list(protocol.TRAIN_OBSERVATION_MONTHS),
        evidence="preflight.json:checks.data.training_rms",
    )
    if (preflight.get("checks") or {}).get("parameter_count", {}).get("observed") != _T007_MODEL_PARAMETERS:
        findings.problems.append("T007 preflight parameter count differs from 3,459")
    findings.require(
        (preflight.get("checks") or {}).get("probe", {}).get("status") == "pass",
        "T007 preflight operator probe did not pass",
    )
    findings.require(
        (preflight.get("checks") or {}).get("resources", {}).get("status") == "pass",
        "T007 preflight resource gate did not pass",
    )

    graph_identity = run.get("graph") or {}
    findings.compare("graph.dataset", graph_identity.get("dataset"), "r0", evidence="run.json:graph")
    findings.compare("graph.published", graph_identity.get("published"), True, evidence="run.json:graph")
    findings.compare("graph.nodes", graph_identity.get("nodes"), expected_nodes, evidence="run.json:graph")
    findings.compare("graph.node_keys_sha256", graph_identity.get("node_keys_sha256"), expected_node_keys_sha256, evidence="run.json:graph")
    findings.require(
        graph_identity.get("coverage_definition_id") == "p1-count-L6-H3-context-qualified-nonself-endpoints-v1",
        "historical graph coverage definition differs",
    )
    graph_file = artifacts.read_json(root / "graph/r0.json")
    findings.require(graph_file.get("identity") == graph_identity, "graph/r0.json identity differs from run.json:graph")
    masks_raw = artifacts.read_json(root / "graph/r0-masks.json")
    findings.require(isinstance(masks_raw, Mapping) and len(masks_raw) >= 7, "T007 graph masks evidence is incomplete")
    try:
        with np.load(root / "graph/r0-inputs.npz", allow_pickle=False) as graph_inputs:
            if not {"node_keys", "edges", "coverage"}.issubset(set(graph_inputs.files)):
                findings.problems.append("graph/r0-inputs.npz is missing node_keys, edges or coverage")
                node_keys = np.zeros((0, 2), dtype=np.int64)
            else:
                node_keys = np.asarray(graph_inputs["node_keys"], dtype=np.int64)
                graph_input_edges = np.asarray(graph_inputs["edges"], dtype=np.int64)
                graph_input_coverage = np.asarray(graph_inputs["coverage"], dtype=bool)
    except (OSError, ValueError) as exc:
        raise HistoricalError(f"cannot read historical graph inputs: {exc}") from exc
    if node_keys.shape != (expected_nodes, 2):
        findings.problems.append(
            f"historical graph node_keys do not have [{expected_nodes},2]"
        )
    elif p01_data_node_keys_sha(node_keys) != expected_node_keys_sha256:
        findings.problems.append("historical graph node_keys digest differs")
    findings.compare("graph.node_keys_count", int(node_keys.shape[0]), expected_nodes, evidence="graph/r0-inputs.npz")
    findings.compare("graph.covered_nodes", int(graph_input_coverage.sum()), int(graph_identity.get("covered_nodes", -1)) if isinstance(graph_identity.get("covered_nodes"), int) else -1, evidence="graph/r0-inputs.npz")
    findings.require(int(graph_input_edges.shape[0]) == int(graph_identity.get("unique_edges", -1)), "historical graph input edge count differs")

    manifest_warnings, manifest_paths = ([], [])
    if verify_manifest:
        manifest_warnings, manifest_paths = _check_manifest_and_files(
            root, manifest, findings, base_paths
        )
        # Every report inventory entry must be present in the historical
        # manifest, but its bytes are not decoded by preflight.
        for relative in ("report/predictions.npz", "report/evidence.npz", "report/report.json"):
            if relative not in set(manifest_paths):
                findings.problems.append(f"historical prediction/report inventory omits {relative}")
    else:
        manifest_paths = sorted((manifest.get("files") or {}).keys())

    # -- record matrix, validation predictions and curves -----------------
    record_a = records.get("a")
    record_b = records.get("b")
    if not isinstance(record_a, list) or not isinstance(record_b, list):
        findings.problems.append("validation/records.json must have a and b record lists")
        record_a, record_b = record_a if isinstance(record_a, list) else [], record_b if isinstance(record_b, list) else []
    findings.compare("records.a_count", len(record_a), 27, evidence="validation/records.json")
    findings.compare("records.b_count", len(record_b), 27, evidence="validation/records.json")
    for label, records_list, repeat in (("a", record_a, "a"), ("b", record_b, "b")):
        slugs = [_slug_of_record(item) for item in records_list]
        if len(set(slugs)) != len(slugs):
            findings.problems.append(f"validation/records.json has duplicate {label} condition")
        if any(item.get("repeat") != repeat for item in records_list):
            findings.problems.append(f"validation/records.json {label} list has a wrong repeat")
    by_record_slug = {_slug_of_record(item): item for item in [*record_a, *record_b]}
    expected_slugs = set(by_slug)
    missing_records = sorted(expected_slugs - set(by_record_slug))
    extra_records = sorted(set(by_record_slug) - expected_slugs)
    if missing_records:
        findings.problems.append(f"historical validation records are incomplete: {missing_records[:8]}")
    if extra_records:
        findings.problems.append(f"historical validation records have extra conditions: {extra_records[:8]}")

    prediction_sha_map = records.get("prediction_sha256")
    if not isinstance(prediction_sha_map, Mapping):
        findings.problems.append("validation/records.json lacks prediction_sha256 inventory")
        prediction_sha_map = {}
    expected_inventory_slugs = {
        condition.slug() for condition in conditions if condition.repeat == "a"
    }
    if set(prediction_sha_map) != expected_inventory_slugs:
        findings.problems.append(
            "validation/records.json prediction_sha256 inventory differs from the 27 a conditions"
        )

    validation_predictions: Dict[str, np.ndarray] = {}
    validation_prediction_sha256: Dict[str, str] = {}
    validation_targets_common: Optional[np.ndarray] = None
    target_digest = None
    fit_checks: List[Dict[str, Any]] = []
    checkpoint_audits: Dict[str, Dict[str, Any]] = {}
    for condition in conditions:
        slug = condition.slug()
        record = by_record_slug.get(slug)
        if record is None:
            continue
        readings: Dict[str, Any] = {"slug": slug}
        condition_payload = record.get("condition")
        expected_payload = condition.identity_payload()
        findings.compare(
            f"condition[{slug}]",
            condition_payload,
            expected_payload,
            evidence=f"validation/records.json:{slug}",
        )
        findings.compare(
            f"condition_id[{slug}]",
            record.get("condition_id"),
            condition.condition_id(),
            evidence=f"validation/records.json:{slug}",
        )
        if condition.repeat == "a":
            findings.compare(
                f"records.prediction_sha256[{slug}]",
                prediction_sha_map.get(slug),
                record.get("validation", {}).get("prediction_sha256"),
                evidence="validation/records.json",
            )
        summary_path = root / "fits" / slug / "summary.json"
        checkpoint_path = root / "fits" / slug / "last.pt"
        validation_path = root / "fits" / slug / "validation-prediction.npz"
        summary = artifacts.read_json(summary_path)
        findings.compare(
            f"summary_equals_record[{slug}]",
            summary,
            record,
            evidence=f"fits/{slug}/summary.json",
        )
        findings.compare(
            f"summary.status[{slug}]",
            summary.get("status"),
            "completed",
            evidence=f"fits/{slug}/summary.json",
        )
        findings.compare(
            f"summary.epochs[{slug}]",
            summary.get("completed_epoch"),
            T007_EXPECTED_EPOCHS,
            evidence=f"fits/{slug}/summary.json",
        )
        findings.compare(
            f"summary.updates[{slug}]",
            summary.get("updates"),
            T007_EXPECTED_UPDATES,
            evidence=f"fits/{slug}/summary.json",
        )
        findings.compare(
            f"summary.history_epochs[{slug}]",
            summary.get("history_epochs"),
            T007_EXPECTED_EPOCHS,
            evidence=f"fits/{slug}/summary.json",
        )
        findings.compare(
            f"summary.scale[{slug}]",
            summary.get("scale"),
            expected_scale,
            evidence=f"fits/{slug}/summary.json",
            equal=(expected_scale is not None and summary.get("scale") is not None and math.isclose(float(summary["scale"]), expected_scale, rel_tol=1e-12, abs_tol=1e-9)),
        )
        findings.compare(
            f"checkpoint_sha256[{slug}]",
            summary.get("checkpoint_sha256"),
            protocol.sha256_file(checkpoint_path),
            evidence=f"fits/{slug}/last.pt",
        )
        findings.compare(
            f"parameter_count[{slug}]",
            (summary.get("parameter_report") or {}).get("observed"),
            _T007_MODEL_PARAMETERS,
            evidence=f"fits/{slug}/summary.json",
        )
        prediction, targets = _load_validation_bundle(validation_path)
        digest = summary_array_sha256(prediction)
        validation_predictions[slug] = prediction
        validation_prediction_sha256[slug] = digest
        findings.compare(
            f"validation_prediction_sha256[{slug}]",
            digest,
            record.get("validation", {}).get("prediction_sha256"),
            evidence=f"fits/{slug}/validation-prediction.npz",
        )
        findings.compare(
            f"validation_shape[{slug}]",
            list(prediction.shape),
            record.get("validation", {}).get("shape"),
            evidence=f"fits/{slug}/summary.json",
        )
        if prediction.shape != (1, len(node_keys), protocol.HORIZON):
            findings.problems.append(
                f"{slug}: validation prediction shape {prediction.shape} differs from "
                f"(1, {len(node_keys)}, {protocol.HORIZON})"
            )
        if targets.shape != prediction.shape:
            findings.problems.append(f"{slug}: validation targets shape differs")
        if validation_targets_common is None:
            validation_targets_common = targets
            target_digest = report_array_sha256(targets)
        elif not np.array_equal(validation_targets_common, targets):
            findings.problems.append(
                f"{slug}: validation labels differ from the common T007 validation target grid"
            )
        metrics = p01_metrics.error_metrics(prediction, targets)
        findings.compare(
            f"validation_MAE[{slug}]",
            float(record.get("validation", {}).get("MAE", float("nan"))),
            float(metrics["MAE"]),
            evidence=f"fits/{slug}/validation-prediction.npz",
        )
        findings.compare(
            f"validation_MSE[{slug}]",
            float(record.get("validation", {}).get("MSE", float("nan"))),
            float(metrics["MSE"]),
            evidence=f"fits/{slug}/validation-prediction.npz",
        )
        best = record.get("best") or {}
        readings.update(
            {
                "best_epoch": best.get("epoch"),
                "best_validation_MAE": best.get("validation_MAE"),
                "best_validation_MSE": best.get("validation_MSE"),
                "validation_prediction_sha256": digest,
                "targets_sha256": target_digest,
                "condition_id": record.get("condition_id"),
                "scale": record.get("scale"),
            }
        )
        if read_checkpoints:
            payload = _load_torch_checkpoint(checkpoint_path)
            findings.require(
                payload.get("kind") == "t007-epoch-checkpoint",
                f"{slug}: last.pt is not a T007 epoch checkpoint",
            )
            findings.require(
                payload.get("scientific_version") == T007_SCIENTIFIC_VERSION,
                f"{slug}: checkpoint scientific version differs",
            )
            findings.require(payload.get("condition_id") == record.get("condition_id"), f"{slug}: checkpoint condition_id differs")
            findings.require(payload.get("condition") == expected_payload, f"{slug}: checkpoint condition differs")
            findings.require(payload.get("epoch") == T007_EXPECTED_EPOCHS, f"{slug}: checkpoint epoch is not 400")
            findings.require(payload.get("updates") == T007_EXPECTED_UPDATES, f"{slug}: checkpoint updates are not 7600")
            history = payload.get("history")
            if not isinstance(history, list) or len(history) != T007_EXPECTED_EPOCHS:
                findings.problems.append(f"{slug}: checkpoint validation history is not 400 epochs")
                history = history if isinstance(history, list) else []
            for expected_epoch, row in enumerate(history, start=1):
                if (
                    not isinstance(row, Mapping)
                    or row.get("epoch") != expected_epoch
                    or row.get("updates") != expected_epoch * protocol.UPDATES_PER_EPOCH
                ):
                    findings.problems.append(
                        f"{slug}: validation history order/update count breaks at epoch {expected_epoch}"
                    )
                    break
                try:
                    value_mse = float(row.get("validation_MSE"))
                    value_mae = float(row.get("validation_MAE"))
                except (TypeError, ValueError):
                    findings.problems.append(f"{slug}: validation history has nonnumeric epoch {expected_epoch}")
                    break
                if not math.isfinite(value_mse) or not math.isfinite(value_mae):
                    findings.problems.append(f"{slug}: validation history is nonfinite at epoch {expected_epoch}")
                    break
            if history:
                earliest = min(
                    history[: T007_EXPECTED_EPOCHS],
                    key=lambda row: (float(row["validation_MSE"]), int(row["epoch"])),
                )
                for field_name in ("epoch", "updates", "validation_MSE", "validation_MAE"):
                    map_name = {
                        "epoch": "epoch",
                        "updates": "updates",
                        "validation_MSE": "validation_MSE",
                        "validation_MAE": "validation_MAE",
                    }[field_name]
                    findings.compare(
                        f"history_best.{map_name}[{slug}]",
                        earliest.get(field_name),
                        best.get(map_name),
                        evidence=f"fits/{slug}/last.pt:history",
                    )
            selected = payload.get("best") or {}
            findings.require(selected.get("epoch") == best.get("epoch"), f"{slug}: checkpoint best epoch differs from summary")
            chosen_state = _validate_model_state(selected.get("model_state"), f"{slug} checkpoint best")
            findings.compare(
                f"best_validation_MSE[{slug}]",
                selected.get("validation", {}).get("MSE"),
                best.get("validation_MSE"),
                evidence=f"fits/{slug}/last.pt:best",
            )
            findings.compare(
                f"best_validation_MAE[{slug}]",
                selected.get("validation", {}).get("MAE"),
                best.get("validation_MAE"),
                evidence=f"fits/{slug}/last.pt:best",
            )
            checkpoint_audits[slug] = {
                "epoch": payload.get("epoch"),
                "updates": payload.get("updates"),
                "best_epoch": selected.get("epoch"),
                "history_epochs": len(history),
                "last_history_mse": float(history[-1].get("validation_MSE")) if history else None,
                "best_validation_MSE": float(best.get("validation_MSE")),
                "best_validation_MAE": float(best.get("validation_MAE")),
                "model_state_sha256": model_state_digest(chosen_state),
                "checkpoint_sha256": protocol.sha256_file(checkpoint_path),
            }
            readings["model_state_sha256"] = checkpoint_audits[slug]["model_state_sha256"]
        fit_checks.append(readings)

    if validation_targets_common is None:
        validation_targets_common = np.empty((0, 0, 0), dtype=np.float64)
        findings.problems.append("no historical validation targets were found")

    # -- selection and repetition receipts --------------------------------
    try:
        selection = _recompute_t007_selection(record_a + record_b)
    except HistoricalError as exc:
        selection = {
            "selected_alpha": None,
            "sensitivity_alpha": None,
            "scores": [],
            "rule": "unavailable",
        }
        findings.problems.append(str(exc))
    if selection.get("selected_alpha") is not None:
        findings.compare(
            "selection.selected_alpha",
            selection["selected_alpha"],
            T007_EXPECTED_SELECTED_ALPHA,
            evidence="validation/records.json:best.validation_MSE",
        )
        findings.compare(
            "selection.sensitivity_alpha",
            selection["sensitivity_alpha"],
            T007_EXPECTED_SENSITIVITY_ALPHA,
            evidence="validation/records.json:best.validation_MSE",
        )
        findings.compare(
            "admission.selection.selected_alpha",
            (admission.get("selection") or {}).get("selected_alpha"),
            selection["selected_alpha"],
            evidence="validation/admission.json",
        )
        findings.compare(
            "admission.selection.sensitivity_alpha",
            (admission.get("selection") or {}).get("sensitivity_alpha"),
            selection["sensitivity_alpha"],
            evidence="validation/admission.json",
        )
        findings.compare(
            "admission.selection.selected_score",
            (admission.get("selection") or {}).get("selected_score"),
            selection["selected_score"],
            evidence="validation/admission.json",
        )
    findings.compare("admission.kind", admission.get("kind"), "t007-validation-admission", evidence="validation/admission.json")
    findings.compare("admission.status", admission.get("status"), "pass", evidence="validation/admission.json")
    findings.compare("admission.dataset", admission.get("dataset"), "r0", evidence="validation/admission.json")
    findings.compare("admission.scientific_version", admission.get("scientific_version"), T007_SCIENTIFIC_VERSION, evidence="validation/admission.json")
    findings.compare("admission.run_id", admission.get("run_id"), T007_R0_RUN_ID, evidence="validation/admission.json")
    findings.compare("admission.frozen", admission.get("frozen"), True, evidence="validation/admission.json")
    findings.compare("admission.test_observations_used", admission.get("test_observations_used"), False, evidence="validation/admission.json")
    findings.compare("admission.learning.status", (admission.get("learning") or {}).get("status"), "pass", evidence="validation/admission.json")
    self_records = [record for record in record_a if record.get('method') == 'self']
    learning_count = sum(bool(record.get('fit_diagnostics', {}).get('fit_learning_passes')) for record in self_records)
    tail_count = sum(bool(record.get('fit_diagnostics', {}).get('checks', {}).get('tail_improvement_at_most_1pct')) for record in self_records)
    findings.require(len(self_records) == 3 and learning_count >= 2 and tail_count >= 2,
                     'historical self learning or tail evidence fails the original gate')
    for field, value in [('self_learning_passes', learning_count), ('self_tail_passes', tail_count)]:
        findings.compare(f'admission.learning.{field}', (admission.get('learning') or {}).get(field), value,
                         evidence='validation/admission.json')
    cohort = admission.get("cohort") or {}
    expected_condition_ids = {
        condition.condition_id() for condition in conditions if condition.repeat == "a"
    }
    findings.compare(
        "admission.cohort.expected_a", cohort.get("expected_a"), 27, evidence="validation/admission.json"
    )
    findings.compare(
        "admission.cohort.expected_b", cohort.get("expected_b"), 27, evidence="validation/admission.json"
    )
    findings.compare(
        "admission.cohort.observed_a", cohort.get("observed_a"), 27, evidence="validation/admission.json"
    )
    findings.compare(
        "admission.cohort.observed_b", cohort.get("observed_b"), 27, evidence="validation/admission.json"
    )
    findings.require(
        set(cohort.get("condition_ids", [])) == expected_condition_ids,
        "admission cohort condition ids differ from the 27 T007 a conditions",
    )
    findings.require(not admission.get("cohort_problems"), "admission cohort_problems is not empty")

    repetition = admission.get("repetition") or {}
    findings.compare("admission.repetition.status", repetition.get("status"), "pass", evidence="validation/admission.json")
    findings.compare("admission.repetition.tolerance", repetition.get("tolerance"), tolerance, evidence="validation/admission.json")
    repetition_entries = repetition.get("entries") or {}
    findings.compare("admission.repetition.entry_count", len(repetition_entries), 27, evidence="validation/admission.json")
    for condition in conditions:
        if condition.repeat != "a":
            continue
        slug = condition.slug()
        other = by_record_slug.get(slug[:-1] + "b")
        record = by_record_slug.get(slug)
        entry = repetition_entries.get(slug)
        if other is None or record is None or entry is None:
            if entry is None:
                findings.problems.append(f"admission repetition is missing {slug}")
            continue
        mae_a = float(record.get("validation", {}).get("MAE"))
        mae_b = float(other.get("validation", {}).get("MAE"))
        normalized = abs(mae_a - mae_b) / max(1.0, abs(mae_a), abs(mae_b))
        prediction_a = validation_predictions.get(slug)
        prediction_b = validation_predictions.get(slug[:-1] + "b")
        max_abs = (
            float(np.max(np.abs(prediction_a - prediction_b)))
            if prediction_a is not None and prediction_b is not None
            else float("nan")
        )
        findings.require(
            normalized <= float(tolerance) if tolerance is not None else False,
            f"{slug}: validation a/b normalized MAE difference {normalized:g} exceeds {tolerance}",
        )
        findings.compare(
            f"repetition.normalized_difference[{slug}]",
            entry.get("normalized_difference", entry.get("normalized_difference")),
            normalized,
            evidence="validation/admission.json:repetition",
        )
        findings.compare(
            f"repetition.max_abs[{slug}]",
            entry.get("max_absolute_prediction_difference"),
            max_abs,
            evidence="validation/admission.json:repetition",
        )
        findings.compare(
            f"repetition.a_MAE[{slug}]",
            entry.get("a_MAE", entry.get("MAE_a")),
            mae_a,
            evidence="validation/admission.json:repetition",
        )
        findings.compare(
            f"repetition.b_MAE[{slug}]",
            entry.get("b_MAE", entry.get("MAE_b")),
            mae_b,
            evidence="validation/admission.json:repetition",
        )
        findings.compare(
            f"repetition.status[{slug}]",
            entry.get("status"),
            "pass" if normalized <= float(tolerance or 0) else "fail",
            evidence="validation/admission.json:repetition",
        )

    findings.raise_if_failed("historical T007 preflight")
    return HistoricalAudit(
        run_dir=root,
        run_id=T007_R0_RUN_ID,
        run=run,
        preflight=preflight,
        manifest=manifest,
        records=records,
        admission=admission,
        selection=selection,
        comparisons=findings.comparisons,
        selection_scores={
            "scores": selection.get("scores"),
            "table": selection.get("table"),
            "selected_alpha": selection.get("selected_alpha"),
            "selected_score": selection.get("selected_score"),
            "sensitivity_alpha": selection.get("sensitivity_alpha"),
            "sensitivity_score": selection.get("sensitivity_score"),
        },
        warnings=findings.warnings,
        manifest_warnings=manifest_warnings,
        fit_checks=fit_checks,
        checkpoint_audits=checkpoint_audits,
        node_keys=node_keys,
        validation_targets=validation_targets_common,
        validation_predictions=validation_predictions,
        validation_prediction_sha256=validation_prediction_sha256,
        archive_reference=archive_reference,
    )


def p01_data_node_keys_sha(keys: np.ndarray) -> str:
    from benchmark.nograph_baseline import data as p01_data

    return p01_data.node_keys_sha256(np.asarray(keys, dtype=np.int64))


# ---------------------------------------------------------------------------
# portable T007 self seed 0 a best-weight anchor
# ---------------------------------------------------------------------------

ANCHOR_KIND = "t010-historical-anchor"
ANCHOR_SLUG = "r0-self-a0-s0-a"
PARAMETER_PREFIX = "parameter::"


@dataclass
class HistoricalAnchor:
    root: Path
    metadata: Dict[str, Any]
    parameters: Dict[str, np.ndarray]
    validation_prediction: np.ndarray
    validation_targets: np.ndarray
    node_keys: np.ndarray


def _anchor_id(metadata: Mapping[str, Any]) -> str:
    return protocol.content_sha256(
        {key: value for key, value in metadata.items() if key != "anchor_id"}
    )


def extract_historical_anchor(
    run_dir: Optional[Path],
    destination: Path,
    *,
    audit: Optional[HistoricalAudit] = None,
) -> HistoricalAnchor:
    """Extract the original self seed 0 a best state and validation arrays.

    Only fit-scope files, the non-test graph key inputs and the CPU-portable
    best weights are read.  The historical run and its predictions are never
    modified.  ``anchor.npz`` contains only numeric arrays and metadata is JSON.
    """
    root = (
        Path(run_dir)
        if run_dir is not None
        else protocol.REPO_ROOT / "research" / "runs" / T007_R0_RUN_ID
    ).resolve()
    if audit is None:
        # This path checks metadata and validation predictions but not all 54
        # checkpoint histories; the selected anchor checkpoint is checked below.
        audit = validate_historical_run(root, read_checkpoints=False)
    if audit.run_dir.resolve() != root:
        raise HistoricalError("anchor extraction audit belongs to a different run_dir")
    destination = Path(destination).expanduser().absolute()
    if destination.is_symlink() or destination.exists():
        raise HistoricalError(
            f"anchor destination already exists or is a symlink: {destination}"
        )
    try:
        destination.resolve().relative_to(root)
    except ValueError:
        pass
    else:
        raise HistoricalError("anchor destination may not be inside the read-only historical run")

    slug = ANCHOR_SLUG
    condition = audit.condition(slug)
    record = audit.summary(slug)
    summary_path = root / "fits" / slug / "summary.json"
    checkpoint_path = root / "fits" / slug / "last.pt"
    validation_path = root / "fits" / slug / "validation-prediction.npz"
    summary = artifacts.read_json(summary_path)
    prediction, targets = _load_validation_bundle(validation_path)
    node_keys = np.asarray(audit.node_keys, dtype=np.int64)
    if len(node_keys) == 0:
        with np.load(root / "graph" / "r0-inputs.npz", allow_pickle=False) as graph_inputs:
            node_keys = np.asarray(graph_inputs["node_keys"], dtype=np.int64)

    payload = _load_torch_checkpoint(checkpoint_path)
    problems: List[str] = []

    def require(condition_ok: bool, message: str) -> None:
        if not condition_ok:
            problems.append(message)

    require(payload.get("kind") == "t007-epoch-checkpoint", "anchor last.pt is not a T007 epoch checkpoint")
    require(payload.get("scientific_version") == T007_SCIENTIFIC_VERSION, "anchor checkpoint scientific version differs")
    require(payload.get("condition_id") == record.get("condition_id"), "anchor checkpoint condition_id differs")
    require(payload.get("epoch") == T007_EXPECTED_EPOCHS, "anchor checkpoint epoch is not 400")
    require(payload.get("updates") == T007_EXPECTED_UPDATES, "anchor checkpoint updates are not 7600")
    history = payload.get("history")
    require(
        isinstance(history, list) and len(history) == T007_EXPECTED_EPOCHS,
        "anchor checkpoint validation history is not 400 epochs",
    )
    selected = payload.get("best")
    if not isinstance(selected, Mapping):
        raise HistoricalError("anchor checkpoint has no selected best state")
    best_record = record.get("best") or {}
    require(selected.get("epoch") == best_record.get("epoch"), "anchor best epoch differs from historical summary")
    require(selected.get("updates") == best_record.get("updates"), "anchor best updates differ from historical summary")
    require(
        int(selected.get("epoch")) == int(
            min(history, key=lambda row: (float(row["validation_MSE"]), int(row["epoch"])))["epoch"]
        )
        if isinstance(history, list) and history
        else False,
        "anchor best epoch is not the earliest minimum validation MSE",
    )
    chosen_state = _validate_model_state(selected.get("model_state"), "historical anchor best")
    require(
        selected.get("validation", {}).get("MSE") == best_record.get("validation_MSE")
        and selected.get("validation", {}).get("MAE") == best_record.get("validation_MAE"),
        "anchor best validation metrics differ from the historical summary",
    )
    digest = summary_array_sha256(prediction)
    require(
        digest == record.get("validation", {}).get("prediction_sha256"),
        "anchor validation prediction digest differs from the historical record",
    )
    require(
        prediction.shape == (1, len(node_keys), protocol.HORIZON)
        and targets.shape == prediction.shape,
        "anchor validation prediction/targets shape differs from the node index and horizon",
    )
    require(
        report_array_sha256(targets) == report_array_sha256(audit.validation_targets),
        "anchor validation targets differ from the common historical target grid",
    )
    expected_node_keys_sha = audit.run.get("data", {}).get("node_keys_sha256")
    require(
        p01_data_node_keys_sha(node_keys) == expected_node_keys_sha,
        "anchor node_keys digest differs",
    )
    require(
        len(node_keys) == int(audit.run.get("data", {}).get("nodes", -1)),
        "anchor node_keys count differs from the historical data identity",
    )
    require(
        protocol.sha256_file(checkpoint_path) == record.get("checkpoint_sha256"),
        "anchor checkpoint file digest differs from the historical summary",
    )
    if problems:
        raise HistoricalError(
            "historical anchor extraction paused: " + "; ".join(problems),
            problems=problems,
            archive_reference=audit.archive_reference,
        )

    metadata: Dict[str, Any] = {
        "kind": ANCHOR_KIND,
        "artifact_format_version": protocol.ARTIFACT_FORMAT_VERSION,
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "source_scientific_version": T007_SCIENTIFIC_VERSION,
        "source_run_id": T007_R0_RUN_ID,
        "source_condition_slug": slug,
        "source_condition_id": record.get("condition_id"),
        "source_condition": record.get("condition"),
        "best_epoch": int(selected.get("epoch")),
        "best_updates": int(selected.get("updates")),
        "best_validation": {
            "MSE": float(selected.get("validation", {}).get("MSE")),
            "MAE": float(selected.get("validation", {}).get("MAE")),
        },
        "scale": float(record.get("scale")),
        "model_state_sha256": model_state_digest(chosen_state),
        "parameter_shapes": {
            name: list(value.shape) for name, value in sorted(chosen_state.items())
        },
        "parameter_dtypes": {
            name: str(value.dtype) for name, value in sorted(chosen_state.items())
        },
        "parameter_count": int(sum(value.size for value in chosen_state.values())),
        "checkpoint_sha256": protocol.sha256_file(checkpoint_path),
        "summary_sha256": protocol.sha256_file(summary_path),
        "validation_prediction_sha256": digest,
        "validation_targets_sha256": report_array_sha256(targets),
        "node_keys_sha256": p01_data_node_keys_sha(node_keys),
        "validation_shape": list(prediction.shape),
        "validation_starts": list(protocol.VALIDATION_STARTS),
        "validation_target_months": ["2023-04", "2023-05", "2023-06"],
        "paths_are_not_identity": True,
        "test_arrays_decoded": False,
        "created_at": _now(),
    }
    metadata["anchor_id"] = _anchor_id(metadata)
    arrays: Dict[str, np.ndarray] = {}
    for name, value in sorted(chosen_state.items()):
        arrays[PARAMETER_PREFIX + name] = value
    arrays["validation_prediction"] = prediction
    arrays["validation_targets"] = targets
    arrays["node_keys"] = node_keys
    destination.mkdir(parents=True, exist_ok=False)
    artifacts.atomic_write_npz(destination / "anchor.npz", arrays)
    artifacts.atomic_write_json(destination / "anchor.json", metadata)
    return HistoricalAnchor(
        root=destination,
        metadata=metadata,
        parameters=chosen_state,
        validation_prediction=prediction,
        validation_targets=targets,
        node_keys=node_keys,
    )


def load_historical_anchor(path: Path) -> HistoricalAnchor:
    """Load and re-verify the portable anchor without reading the source run."""
    root = Path(path)
    metadata = artifacts.read_json(root / "anchor.json")
    if metadata.get("kind") != ANCHOR_KIND:
        raise HistoricalError(f"{root} is not a T010 historical anchor")
    if metadata.get("anchor_id") != _anchor_id(metadata):
        raise HistoricalError("historical anchor metadata digest differs")
    try:
        with np.load(root / "anchor.npz", allow_pickle=False) as bundle:
            arrays = {name: np.asarray(bundle[name]) for name in bundle.files}
    except (OSError, ValueError) as exc:
        raise HistoricalError(f"cannot read historical anchor arrays: {exc}") from exc
    parameters: Dict[str, np.ndarray] = {}
    for name in _T007_MODEL_SHAPES:
        key = PARAMETER_PREFIX + name
        if key not in arrays:
            raise HistoricalError(f"historical anchor misses parameter {name}")
        value = arrays[key]
        if tuple(value.shape) != _T007_MODEL_SHAPES[name]:
            raise HistoricalError(f"historical anchor parameter {name} shape differs")
        if str(value.dtype) != metadata.get("parameter_dtypes", {}).get(name):
            raise HistoricalError(f"historical anchor parameter {name} dtype differs")
        parameters[name] = value
    if model_state_digest(parameters) != metadata.get("model_state_sha256"):
        raise HistoricalError("historical anchor parameter digest differs")
    if sum(value.size for value in parameters.values()) != int(metadata.get("parameter_count", -1)):
        raise HistoricalError("historical anchor parameter count differs")
    prediction = np.asarray(arrays.get("validation_prediction"))
    targets = np.asarray(arrays.get("validation_targets"))
    node_keys = np.asarray(arrays.get("node_keys"), dtype=np.int64)
    if summary_array_sha256(prediction) != metadata.get("validation_prediction_sha256"):
        raise HistoricalError("historical anchor validation prediction digest differs")
    if report_array_sha256(targets) != metadata.get("validation_targets_sha256"):
        raise HistoricalError("historical anchor validation targets digest differs")
    if p01_data_node_keys_sha(node_keys) != metadata.get("node_keys_sha256"):
        raise HistoricalError("historical anchor node keys digest differs")
    if list(prediction.shape) != metadata.get("validation_shape"):
        raise HistoricalError("historical anchor validation shape differs")
    return HistoricalAnchor(
        root=root,
        metadata=metadata,
        parameters=parameters,
        validation_prediction=prediction,
        validation_targets=targets,
        node_keys=node_keys,
    )


# ---------------------------------------------------------------------------
# report-stage historical arrays, old scores and repeats
# ---------------------------------------------------------------------------

REPORT_BASELINE_KEYS = ("LastValue", "SharedRidge")


def _normalized_mae_difference(mae_a: float, mae_b: float) -> float:
    return abs(float(mae_a) - float(mae_b)) / max(
        1.0, abs(float(mae_a)), abs(float(mae_b))
    )


def _score_method(
    prediction: np.ndarray,
    labels: np.ndarray,
    masks: Mapping[str, np.ndarray],
) -> Dict[str, Any]:
    array = np.ascontiguousarray(np.asarray(prediction, dtype=np.float64))
    if array.shape != labels.shape:
        raise HistoricalError(
            f"prediction shape {array.shape} differs from common label grid {labels.shape}"
        )
    if not np.isfinite(array).all():
        raise HistoricalError("historical prediction contains nonfinite values")
    overall = p01_metrics.error_metrics(array, labels)
    windows = {
        f"start_{int(start)}": p01_metrics.error_metrics(array[index], labels[index])
        for index, start in enumerate(protocol.TEST_STARTS)
    }
    horizons = p01_metrics.horizon_metrics(array, labels)
    groups = p01_metrics.masked_group_metrics(
        array,
        labels,
        masks,
        global_absolute=float(overall["absolute_error_sum"]),
        global_squared=float(overall["squared_error_sum"]),
    )
    clipped = np.clip(array, 0.0, None)
    clipped_metrics = p01_metrics.error_metrics(clipped, labels)
    return {
        "overall": overall,
        "windows": windows,
        "horizons": horizons,
        "groups": groups,
        "negative_prediction_ratio": float((array < 0).mean()),
        "clipping_sensitivity": {
            "definition": "predictions clipped to >= 0 after fitting; diagnostic only",
            "MAE": float(clipped_metrics["MAE"]),
            "MSE": float(clipped_metrics["MSE"]),
            "RMSE": float(clipped_metrics["RMSE"]),
            "MAE_change": float(clipped_metrics["MAE"] - overall["MAE"]),
            "MSE_change": float(clipped_metrics["MSE"] - overall["MSE"]),
        },
    }


def _group_masks(
    coverage: np.ndarray, activity_masks: Mapping[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    masks = {
        name: np.asarray(mask, dtype=bool)
        for name, mask in sorted(activity_masks.items())
        if np.asarray(mask).dtype == np.bool_
    }
    masks.update(p01_metrics.neighbor_group_masks(coverage))
    return masks


def _recompute_historical_methods(
    predictions: Mapping[str, np.ndarray],
    labels: np.ndarray,
    coverage: np.ndarray,
    activity_masks: Mapping[str, np.ndarray],
) -> Dict[str, Any]:
    masks = _group_masks(coverage, activity_masks)
    methods: Dict[str, Any] = {}
    total_elements = int(labels.size)
    total_nodes = int(labels.shape[1])
    keys = [
        condition.predict_key()
        for condition in historical_conditions()
        if condition.repeat == "a"
    ] + list(REPORT_BASELINE_KEYS)
    for key in keys:
        methods[key] = _score_method(predictions[key], labels, masks)
        for name, group in methods[key]["groups"].items():
            elements = int(group.get("elements") or 0)
            nodes = int(group.get("nodes") or 0)
            group["element_share"] = float(elements) / float(total_elements) if total_elements else None
            group["node_share"] = float(nodes) / float(total_nodes) if total_nodes else None
    for key in methods:
        for name, group in methods[key]["groups"].items():
            reference = methods["LastValue"]["groups"].get(name, {})
            if group.get("MAE") is not None and reference.get("MAE") is not None:
                group["MAE_minus_LastValue"] = float(group["MAE"] - reference["MAE"])
                group["MSE_minus_LastValue"] = float(group["MSE"] - reference["MSE"])
    return methods


def _recompute_test_repetition(
    predictions: Mapping[str, np.ndarray],
    labels: np.ndarray,
    *,
    device: str,
    admission: Mapping[str, Any],
) -> Dict[str, Any]:
    tolerance = _T007_TOLERANCE_BY_DEVICE.get(device)
    if tolerance is None:
        raise HistoricalError(f"no T007 tolerance exists for historical device {device!r}")
    entries: Dict[str, Any] = {}
    problems: List[str] = []
    for condition in historical_conditions():
        if condition.repeat != "a":
            continue
        key = condition.predict_key()
        try:
            prediction_a = np.asarray(predictions[key], dtype=np.float64)
            prediction_b = np.asarray(predictions[f"repeat-b-{key}"], dtype=np.float64)
            if prediction_a.shape != labels.shape or prediction_b.shape != labels.shape:
                raise HistoricalError("a/b prediction shape differs from the common labels")
            if not np.isfinite(prediction_a).all() or not np.isfinite(prediction_b).all():
                raise HistoricalError("a/b prediction is nonfinite")
        except (KeyError, HistoricalError) as exc:
            problems.append(f"{condition.slug()}: {exc}")
            continue
        mae_a = float(p01_metrics.error_metrics(prediction_a, labels)["MAE"])
        mae_b = float(p01_metrics.error_metrics(prediction_b, labels)["MAE"])
        difference = _normalized_mae_difference(mae_a, mae_b)
        max_abs = float(np.max(np.abs(prediction_a - prediction_b)))
        passed = bool(difference <= tolerance)
        if not passed:
            problems.append(
                f"{condition.slug()}: test a/b normalized MAE difference {difference:g} "
                f"exceeds {tolerance:g}"
            )
        entries[condition.slug()] = {
            "MAE_a": mae_a,
            "MAE_b": mae_b,
            "normalized_difference": difference,
            "max_absolute_prediction_difference": max_abs,
            "tolerance": tolerance,
            "status": "pass" if passed else "fail",
        }
    return {
        "rule": "same P01 6.2 tolerance applied after the frozen selection",
        "tolerance": tolerance,
        "entries": entries,
        "status": "pass" if not problems else "fail",
        "problems": problems,
        "selection_unchanged": True,
        "admission_id": admission.get("admission_id"),
    }


@dataclass
class HistoricalReportBundle:
    run_dir: Path
    predictions: Dict[str, np.ndarray]
    labels: np.ndarray
    keys: np.ndarray
    coverage: np.ndarray
    activity_masks: Dict[str, np.ndarray]
    evidence: Dict[str, np.ndarray]
    report: Dict[str, Any]
    audit: HistoricalAudit
    comparisons: List[Dict[str, Any]]
    receipt: Dict[str, Any]

    def _arrays(self) -> Dict[str, np.ndarray]:
        return {str(key): np.asarray(value) for key, value in self.evidence.items()}

    def as_receipt(self) -> Dict[str, Any]:
        return dict(self.receipt)


def _load_npz_all(path: Path, label: str) -> Dict[str, np.ndarray]:
    try:
        with np.load(path, allow_pickle=False) as bundle:
            return {name: np.asarray(bundle[name]) for name in bundle.files}
    except (OSError, ValueError, KeyError, EOFError) as exc:
        raise HistoricalError(f"cannot decode {label} {path}: {exc}") from exc


def _mismatch_detail(left: np.ndarray, right: np.ndarray) -> Dict[str, Any]:
    if left.shape != right.shape:
        return {"shape_left": list(left.shape), "shape_right": list(right.shape)}
    different = np.argwhere(left != right)
    if different.size == 0:
        return {}
    first = tuple(int(value) for value in different[0])
    return {
        "different_elements": int(different.shape[0]),
        "first_index": list(first),
        "left_value": (
            left[first].item() if hasattr(left[first], "item") else left[first].tolist()
        ),
        "right_value": (
            right[first].item() if hasattr(right[first], "item") else right[first].tolist()
        ),
    }


def load_historical_report(
    run_dir: Optional[Path] = None,
    *,
    admission: Mapping[str, Any],
    report_data: Any,
    audit: Optional[HistoricalAudit] = None,
) -> HistoricalReportBundle:
    """Decode and verify the saved T007 report only after T010 admission.

    Every prediction key, label, canonical key, mask and score is checked
    element by element against the T010 report grid.  A shape-equal permutation
    is not accepted and is never silently sorted or relabeled.
    """
    if run_dir is None and audit is not None:
        root = audit.run_dir.resolve()
    else:
        root = (
            Path(run_dir)
            if run_dir is not None
            else protocol.REPO_ROOT / "research" / "runs" / T007_R0_RUN_ID
        ).resolve()
    t010_data.TEST_ACCESS.require_historical(
        "t010-historical-report", admission, "report/predictions.npz+report/evidence.npz"
    )
    if audit is None:
        audit = validate_historical_run(root, read_checkpoints=False)
    if audit.run_dir.resolve() != root:
        raise HistoricalError("historical audit belongs to a different run_dir")
    findings = _Findings(audit.archive_reference)
    manifest_files = (audit.manifest.get("files") or {}) if audit.manifest else {}
    for relative in ("report/predictions.npz", "report/evidence.npz", "report/report.json"):
        path = root / relative
        if not path.is_file():
            findings.missing_file(path, relative)
            continue
        expected = manifest_files.get(relative)
        actual = protocol.sha256_file(path)
        if expected != actual:
            findings.problems.append(
                f"historical report file {relative} does not match its manifest digest"
            )
    findings.raise_if_failed("historical report admission", test_arrays_decoded=True)
    predictions = _load_npz_all(root / "report" / "predictions.npz", "historical predictions")
    evidence = _load_npz_all(root / "report" / "evidence.npz", "historical evidence")
    report = artifacts.read_json(root / "report" / "report.json")

    for name in ("keys", "labels", "coverage"):
        if name not in evidence:
            findings.problems.append(f"historical evidence.npz is missing {name}")
    if findings.problems:
        findings.raise_if_failed("historical report evidence", test_arrays_decoded=True)
    raw_keys = np.asarray(evidence["keys"])
    raw_labels = np.asarray(evidence["labels"])
    raw_coverage = np.asarray(evidence["coverage"])
    if raw_keys.dtype != np.int64:
        findings.problems.append(
            f"historical evidence keys must be int64, got {raw_keys.dtype}"
        )
    if raw_labels.dtype != np.float64:
        findings.problems.append(
            f"historical evidence labels must be float64, got {raw_labels.dtype}"
        )
    if raw_coverage.dtype != np.bool_:
        findings.problems.append(
            f"historical evidence coverage must be bool, got {raw_coverage.dtype}"
        )
    keys = raw_keys
    labels = raw_labels
    coverage = raw_coverage.astype(np.bool_)
    expected_keys = np.asarray(report_data.node_keys, dtype=np.int64)
    expected_labels = np.asarray(report_data.test_targets, dtype=np.float64)
    findings.compare(
        "historical.keys_shape",
        list(keys.shape),
        list(expected_keys.shape),
        evidence="report/evidence.npz:keys",
        equal=keys.shape == expected_keys.shape,
    )
    if keys.shape == expected_keys.shape:
        equal = np.array_equal(keys.astype(np.int64), expected_keys)
        findings.compare(
            "historical.keys_elementwise",
            True,
            True,
            evidence="report/evidence.npz:keys",
            equal=equal,
        )
        if not equal:
            findings.problems.append(
                "historical canonical keys differ from the T010 grid element by element: "
                f"{_mismatch_detail(keys.astype(np.int64), expected_keys)}"
            )
    else:
        findings.problems.append("historical canonical keys shape differs from the T010 grid")
    findings.compare(
        "historical.labels_shape",
        list(labels.shape),
        list(expected_labels.shape),
        evidence="report/evidence.npz:labels",
        equal=labels.shape == expected_labels.shape,
    )
    if labels.shape == expected_labels.shape:
        equal = np.array_equal(labels, expected_labels)
        findings.compare(
            "historical.labels_elementwise",
            True,
            True,
            evidence="report/evidence.npz:labels",
            equal=equal,
        )
        if not equal:
            findings.problems.append(
                "historical labels differ from the T010 test labels element by element: "
                f"{_mismatch_detail(labels, expected_labels)}"
            )
    else:
        findings.problems.append("historical labels shape differs from the T010 test grid")
    expected_windows = list(protocol.TEST_STARTS)
    expected_months = [
        list(p01.MONTHS[start + p01.INPUT_LENGTH : start + p01.INPUT_LENGTH + p01.HORIZON])
        for start in protocol.TEST_STARTS
    ]
    if list((getattr(report_data, "identity", {}) or {}).get("decoded_months", [])) != list(p01.MONTHS):
        findings.problems.append(
            "T010 report data were not decoded from the complete 36-month month list"
        )
    if list(getattr(report_data, "starts", ())) != expected_windows:
        findings.problems.append(
            "T010 report data starts differ from the historical four test windows"
        )
    findings.comparisons.append(
        {
            "field": "historical.window_target_months",
            "historical": expected_months,
            "t010": expected_months,
            "match": True,
            "evidence": "report/report.json grid windows + T010 report_data starts",
            "difference": None,
        }
    )
    if not all(
        len(months) == protocol.HORIZON for months in expected_months
    ):
        findings.problems.append("protocol target months are not horizon-sized")
    expected_elements = len(expected_windows) * expected_labels.shape[1] * protocol.HORIZON
    if labels.size != expected_elements:
        findings.problems.append(
            f"historical labels have {labels.size} elements, expected {expected_elements}"
        )

    # Masks are fixed by the true published T007 graph and by T010 training data.
    expected_activity = t010_data.training_masks(
        np.asarray(report_data.signal, dtype=np.float64)[
            :, : p01.TRAIN_OBSERVATION_MONTH_COUNT
        ]
    )
    expected_evidence: Dict[str, np.ndarray] = {
        "keys": keys,
        "labels": labels,
        "coverage": coverage,
    }
    for name, mask in sorted(expected_activity.items()):
        evidence_name = f"mask_{name}"
        if evidence_name not in evidence:
            findings.problems.append(f"historical evidence is missing {evidence_name}")
            continue
        saved = np.asarray(evidence[evidence_name])
        findings.compare(
            f"historical.{evidence_name}",
            True,
            True,
            evidence=f"report/evidence.npz:{evidence_name}",
            equal=saved.shape == mask.shape and np.array_equal(saved, mask),
        )
        if saved.shape != mask.shape or not np.array_equal(saved, mask):
            findings.problems.append(
                f"historical {evidence_name} differs from the T010 training/activity mask"
            )
        expected_evidence[evidence_name] = saved
    expected_evidence_names = {"keys", "labels", "coverage"} | {
        f"mask_{name}" for name in expected_activity
    }
    if set(evidence) != expected_evidence_names:
        findings.problems.append(
            "historical evidence array inventory differs from the frozen mask set: "
            f"missing={sorted(expected_evidence_names - set(evidence))[:8]} "
            f"extra={sorted(set(evidence) - expected_evidence_names)[:8]}"
        )
    try:
        with np.load(root / "graph" / "r0-inputs.npz", allow_pickle=False) as graph_inputs:
            graph_edges = np.asarray(graph_inputs["edges"], dtype=np.int64).reshape(-1, 2)
            graph_node_keys = np.asarray(graph_inputs["node_keys"], dtype=np.int64)
    except (OSError, ValueError) as exc:
        raise HistoricalError(f"cannot read T007 graph inputs for coverage: {exc}") from exc
    graph_coverage = np.zeros(len(graph_node_keys), dtype=np.bool_)
    if graph_edges.size:
        graph_coverage[np.unique(graph_edges.reshape(-1))] = True
    findings.compare(
        "historical.coverage_from_published_graph",
        True,
        True,
        evidence="graph/r0-inputs.npz:edges",
        equal=graph_coverage.shape == coverage.shape and np.array_equal(graph_coverage, coverage),
    )
    if not np.array_equal(graph_coverage, coverage):
        findings.problems.append(
            "historical coverage mask is not the non-self endpoint coverage of the T007 published graph"
        )
    if not np.array_equal(graph_node_keys, expected_keys):
        findings.problems.append("T007 graph node_keys differ from the T010 canonical keys")

    # Report grid, evidence hashes and selection/admission binding.
    grid = report.get("grid") or {}
    expected_grid = {
        "windows": expected_windows,
        "input_length": protocol.INPUT_LENGTH,
        "horizon": protocol.HORIZON,
        "nodes": int(expected_keys.shape[0]),
        "elements": int(labels.size),
        "node_keys_sha256": report_array_sha256(keys),
        "labels_sha256": report_array_sha256(labels),
        "coverage_sha256": report_array_sha256(coverage.astype(np.uint8)),
        "covered_nodes": int(coverage.sum()),
        "same_labels_and_masks_for_every_method": True,
    }
    for field_name, expected in expected_grid.items():
        findings.compare(
            f"report.grid.{field_name}",
            grid.get(field_name),
            expected,
            evidence="report/report.json:grid",
        )
    expected_activity_groups = sorted(
        name for name, mask in expected_activity.items() if mask.dtype == np.bool_ and name.startswith("activity_")
    )
    findings.compare(
        "report.grid.activity_groups",
        grid.get("activity_groups"),
        expected_activity_groups,
        evidence="report/report.json:grid",
    )
    findings.compare(
        "report.grid.coverage_definition_id",
        grid.get("coverage_definition_id"),
        audit.run.get("graph", {}).get("coverage_definition_id"),
        evidence="report/report.json:grid",
    )
    evidence_report = report.get("evidence") or {}
    findings.compare(
        "report.evidence.labels_sha256",
        evidence_report.get("labels_sha256"),
        report_array_sha256(labels),
        evidence="report/report.json:evidence",
    )
    findings.compare(
        "report.evidence.keys_sha256",
        evidence_report.get("keys_sha256"),
        report_array_sha256(keys),
        evidence="report/report.json:evidence",
    )
    saved_prediction_sha = evidence_report.get("prediction_sha256") or {}
    saved_mask_sha = evidence_report.get("activity_masks_sha256") or {}
    for name, mask in sorted(expected_activity.items()):
        findings.compare(
            f"report.evidence.activity_masks_sha256.{name}",
            saved_mask_sha.get(name),
            report_array_sha256(mask),
            evidence="report/report.json:evidence",
        )

    expected_prediction_keys = sorted(
        {condition.npz_key() for condition in historical_conditions()}
        | set(REPORT_BASELINE_KEYS)
    )
    expected_method_keys = sorted(
        {
            condition.predict_key()
            for condition in historical_conditions()
            if condition.repeat == "a"
        }
        | set(REPORT_BASELINE_KEYS)
    )
    all_predictions_valid = set(predictions) == set(expected_prediction_keys)
    if not all_predictions_valid:
        findings.problems.append(
            "historical predictions inventory differs from the 54 conditions plus two baselines: "
            f"missing={sorted(set(expected_prediction_keys) - set(predictions))[:8]} "
            f"extra={sorted(set(predictions) - set(expected_prediction_keys))[:8]}"
        )
    if set(saved_prediction_sha) != set(expected_prediction_keys):
        findings.problems.append(
            "historical report evidence prediction inventory differs from the 56 prediction keys"
        )
    for key, value in sorted(predictions.items()):
        array = np.asarray(value)
        if list(array.shape) != [len(expected_windows), int(expected_keys.shape[0]), protocol.HORIZON]:
            findings.problems.append(f"historical prediction {key} has shape {array.shape}")
            all_predictions_valid = False
            continue
        if not np.isfinite(array).all():
            findings.problems.append(f"historical prediction {key} contains nonfinite values")
            all_predictions_valid = False
        findings.compare(
            f"report.evidence.prediction_sha256[{key}]",
            saved_prediction_sha.get(key),
            report_array_sha256(array),
            evidence="report/predictions.npz",
        )
    predictions_clean = {
        key: np.asarray(value, dtype=np.float64) for key, value in predictions.items()
    }
    lv = last_value(np.asarray(report_data.test_inputs, dtype=np.float64))
    findings.compare(
        "historical.LastValue_equals_same_window_input",
        True,
        True,
        evidence="report/predictions.npz:LastValue",
        equal=("LastValue" in predictions_clean and np.array_equal(predictions_clean["LastValue"], lv)),
    )
    if "LastValue" not in predictions_clean or not np.array_equal(predictions_clean["LastValue"], lv):
        findings.problems.append("historical LastValue does not equal the last observation repeated for three horizons")

    # Old scores and the independent test repeats, recomputed from arrays.
    repeat_receipt: Optional[Dict[str, Any]] = None
    if all_predictions_valid:
        recomputed_methods = _recompute_historical_methods(
            predictions_clean, labels, coverage, expected_activity
        )
        score_differences = _deep_numeric_difference(
            recomputed_methods, report.get("methods"), "methods"
        )
        findings.compare(
            "report.methods_recomputed",
            True,
            True,
            evidence="report/predictions.npz+evidence.npz",
            equal=not score_differences,
        )
        if score_differences:
            findings.problems.append(
                "historical report scores differ from recomputation: " + "; ".join(score_differences[:8])
            )
        repeat_receipt = _recompute_test_repetition(
            predictions_clean,
            labels,
            device=str(audit.run.get("settings", {}).get("device")),
            admission=audit.admission,
        )
        repeat_differences = _deep_numeric_difference(
            repeat_receipt, report.get("test_repetition"), "test_repetition"
        )
        findings.compare(
            "report.test_repetition_recomputed",
            True,
            True,
            evidence="report/predictions.npz+evidence.npz",
            equal=not repeat_differences,
        )
        if repeat_differences:
            findings.problems.append(
                "historical test repetition differs from recomputation: "
                + "; ".join(repeat_differences[:8])
            )
    else:
        findings.problems.append(
            "historical old scores and test repetition were not recomputed because the prediction inventory is invalid"
        )
    findings.compare(
        "report.kind", report.get("kind"), "t007-report", evidence="report/report.json"
    )
    findings.compare(
        "report.scientific_version", report.get("scientific_version"), T007_SCIENTIFIC_VERSION, evidence="report/report.json"
    )
    findings.compare("report.dataset", report.get("dataset"), "r0", evidence="report/report.json")
    findings.compare("report.status", report.get("status"), "pass", evidence="report/report.json")
    findings.compare("report.saved_evidence_complete", report.get("saved_evidence_complete"), True, evidence="report/report.json")
    findings.compare(
        "report.admission.admission_id",
        (report.get("admission") or {}).get("admission_id"),
        audit.admission.get("admission_id"),
        evidence="report/report.json:admission",
    )
    findings.compare(
        "report.admission.selected_alpha",
        (report.get("admission") or {}).get("selected_alpha"),
        audit.admission.get("selection", {}).get("selected_alpha"),
        evidence="report/report.json:admission",
    )
    findings.compare(
        "report.selection.selected_alpha",
        (report.get("selection") or {}).get("selected_alpha"),
        audit.admission.get("selection", {}).get("selected_alpha"),
        evidence="report/report.json:selection",
    )
    findings.compare(
        "report.selection.sensitivity_alpha",
        (report.get("selection") or {}).get("sensitivity_alpha"),
        audit.admission.get("selection", {}).get("sensitivity_alpha"),
        evidence="report/report.json:selection",
    )
    findings.compare(
        "report.admission.test_observations_used",
        (report.get("admission") or {}).get("test_observations_used"),
        False,
        evidence="report/report.json:admission",
    )
    expected_report_id = protocol.content_sha256(
        {key: value for key, value in report.items() if key != "report_id"}
    )
    findings.compare(
        "report.report_id",
        report.get("report_id"),
        expected_report_id,
        evidence="report/report.json",
    )
    findings.raise_if_failed("historical report verification", test_arrays_decoded=True)

    receipt = {
        "status": "pass",
        "kind": "t010-historical-report-import",
        "run_id": T007_R0_RUN_ID,
        "admission_id": admission.get("admission_id"),
        "report_id": report.get("report_id"),
        "report_sha256": protocol.sha256_file(root / "report" / "report.json"),
        "predictions_sha256": protocol.sha256_file(root / "report" / "predictions.npz"),
        "evidence_sha256": protocol.sha256_file(root / "report" / "evidence.npz"),
        "prediction_count": len(predictions),
        "keys_sha256": report_array_sha256(keys),
        "labels_sha256": report_array_sha256(labels),
        "windows": expected_windows,
        "target_months": expected_months,
        "old_scores_match": True,
        "test_repetition_match": True,
        "test_arrays_decoded": True,
        "max_abs_test_a_b_prediction_difference": max(
            (
                float(entry["max_absolute_prediction_difference"])
                for entry in (repeat_receipt or {}).get("entries", {}).values()
            ),
            default=0.0,
        ),
        "identical_predictions_saved_with_difference_comparison": True,
    }
    return HistoricalReportBundle(
        run_dir=root,
        predictions=predictions_clean,
        labels=labels,
        keys=keys,
        coverage=coverage,
        activity_masks={
            name: mask for name, mask in expected_activity.items()
        },
        evidence={
            **expected_evidence,
            **{f"mask_{name}": mask for name, mask in expected_activity.items()},
        },
        report=report,
        audit=audit,
        comparisons=findings.comparisons,
        receipt=receipt,
    )


def persist_historical_report(bundle: HistoricalReportBundle, destination: Path) -> Dict[str, Any]:
    """Write all old predictions/evidence and the difference audit to T010 output."""
    destination = Path(destination).expanduser().absolute()
    if destination.is_symlink() or destination.exists():
        raise HistoricalError(
            f"historical report destination already exists or is a symlink: {destination}"
        )
    try:
        destination.resolve().relative_to(bundle.run_dir.resolve())
    except ValueError:
        pass
    else:
        raise HistoricalError("historical report import may not write inside the read-only source run")
    destination.mkdir(parents=True, exist_ok=False)
    prediction_path = destination / "historical-predictions.npz"
    evidence_path = destination / "historical-evidence.npz"
    artifacts.atomic_write_npz(prediction_path, bundle.predictions)
    artifacts.atomic_write_npz(evidence_path, bundle._arrays())
    receipt = dict(bundle.receipt)
    receipt.update(
        {
            "destination": str(destination),
            "saved_prediction_file": prediction_path.name,
            "saved_prediction_file_sha256": protocol.sha256_file(prediction_path),
            "saved_evidence_file": evidence_path.name,
            "saved_evidence_file_sha256": protocol.sha256_file(evidence_path),
            "all_old_predictions_saved": len(bundle.predictions),
            "difference_comparison_file": "historical-report-audit.json",
        }
    )
    # The full comparison table is saved as evidence; the receipt is its index.
    artifacts.atomic_write_json(
        destination / "historical-report-audit.json",
        {
            "kind": "t010-historical-report-audit",
            "receipt": receipt,
            "comparisons": bundle.comparisons,
            "report_id": bundle.report.get("report_id"),
            "source_run_id": T007_R0_RUN_ID,
            "no_historical_retraining": True,
            "test_arrays_decoded": True,
        },
    )
    artifacts.atomic_write_json(destination / "historical-import-receipt.json", receipt)
    return receipt


def import_historical_report(
    run_dir: Optional[Path],
    destination: Path,
    *,
    admission: Mapping[str, Any],
    report_data: Any,
    audit: Optional[HistoricalAudit] = None,
) -> Dict[str, Any]:
    bundle = load_historical_report(
        run_dir, admission=admission, report_data=report_data, audit=audit
    )
    return persist_historical_report(bundle, destination)


# ---------------------------------------------------------------------------
# simple baselines reused only when aligned with the T010 grid
# ---------------------------------------------------------------------------


@dataclass
class LastValueReference:
    prediction: np.ndarray
    identity: Dict[str, Any]
    receipt: Dict[str, Any]


@dataclass
class SharedRidgeReference:
    prediction: np.ndarray
    validation_prediction: np.ndarray
    identity: Dict[str, Any]
    receipt: Dict[str, Any]


def last_value(test_inputs: np.ndarray) -> np.ndarray:
    """Repeat each window's last visible observation for all three horizons."""
    values = np.asarray(test_inputs, dtype=np.float64)
    if values.ndim != 3 or values.shape[2] != p01.INPUT_LENGTH:
        raise HistoricalError(
            f"LastValue needs [windows, nodes, {p01.INPUT_LENGTH}] test inputs, got {values.shape}"
        )
    if not np.isfinite(values).all():
        raise HistoricalError("LastValue inputs contain nonfinite values")
    return np.repeat(values[:, :, -1:], p01.HORIZON, axis=2)


def verify_last_value_reference(
    *,
    admission: Mapping[str, Any],
    test_inputs: np.ndarray,
    labels: np.ndarray,
    saved_prediction: Optional[np.ndarray] = None,
) -> LastValueReference:
    """Recompute LastValue and accept a saved copy only if exactly aligned."""
    t010_data.TEST_ACCESS.require_historical(
        "t010-historical-lastvalue", admission, "derived:LastValue"
    )
    prediction = last_value(test_inputs)
    labels_array = np.asarray(labels, dtype=np.float64)
    if prediction.shape != labels_array.shape or not np.isfinite(labels_array).all():
        raise HistoricalError("LastValue grid shape or finite labels differ")
    if saved_prediction is not None:
        saved = np.asarray(saved_prediction, dtype=np.float64)
        if saved.shape != prediction.shape or not np.array_equal(saved, prediction):
            raise HistoricalError(
                "saved LastValue is not exactly the aligned last-visible-input prediction"
            )
    metrics = p01_metrics.error_metrics(prediction, labels_array)
    digest = report_array_sha256(prediction)
    identity = {
        "kind": "same_window_input",
        "definition": "last visible observation repeated for all three horizons",
        "input_length": p01.INPUT_LENGTH,
        "horizon": p01.HORIZON,
        "windows": list(protocol.TEST_STARTS),
        "prediction_sha256": digest,
        "labels_sha256": report_array_sha256(labels_array),
    }
    receipt = {
        "status": "pass",
        "identity": identity,
        "MAE": float(metrics["MAE"]),
        "MSE": float(metrics["MSE"]),
        "RMSE": float(metrics["RMSE"]),
        "saved_prediction_reused": saved_prediction is not None,
        "saved_prediction_exact_match": (
            True
            if saved_prediction is None
            else bool(np.array_equal(np.asarray(saved_prediction, dtype=np.float64), prediction))
        ),
    }
    return LastValueReference(prediction=prediction, identity=identity, receipt=receipt)


def _load_npy_bytes(data: bytes, label: str) -> np.ndarray:
    try:
        loaded = np.load(io.BytesIO(data), allow_pickle=False)
        if hasattr(loaded, "files"):
            with loaded as bundle:
                if len(bundle.files) != 1:
                    raise HistoricalError(f"{label} does not contain exactly one array")
                return np.asarray(bundle[bundle.files[0]])
        return np.asarray(loaded)
    except (OSError, ValueError, EOFError) as exc:
        raise HistoricalError(f"cannot decode {label}: {exc}") from exc


def _compare_metric_fields(
    recomputed: Mapping[str, Any],
    saved: Mapping[str, Any],
    label: str,
) -> List[str]:
    fields = (
        "MAE",
        "MSE",
        "RMSE",
        "absolute_error_sum",
        "squared_error_sum",
        "elements",
        "negative_prediction_ratio",
    )
    differences = []
    for field_name in fields:
        if field_name not in saved:
            continue
        if field_name not in recomputed or not _close(recomputed[field_name], saved[field_name], abs_tol=1e-7, rel_tol=1e-10):
            differences.append(
                f"{label}.{field_name}: saved {saved.get(field_name)!r} != recomputed {recomputed.get(field_name)!r}"
            )
    return differences


def load_frozen_shared_ridge(
    archive_path: Path,
    *,
    admission: Mapping[str, Any],
    fit_data: Any,
    report_data: Any,
    historical_report: Optional[HistoricalReportBundle] = None,
) -> SharedRidgeReference:
    """Verify the frozen T007 SharedRidge archive against the T010 grid.

    Identity requires provenance dataset/mode/source/node keys, frozen windows
    (train/validation/test), validation and test gold arrays, archive-internal
    file hashes, saved metrics and LastValue predictions to agree.  Only then
    is the frozen SharedRidge prediction reused.
    """
    path = Path(archive_path)
    t010_data.TEST_ACCESS.require_historical(
        "t010-historical-sharedridge", admission, str(path)
    )
    if not path.is_file():
        raise HistoricalError(f"frozen SharedRidge archive does not exist: {path}")
    problems: List[str] = []
    archive_sha = protocol.sha256_file(path)
    expected_prefix = path.name
    if path.name.endswith(".tar.gz"):
        expected_prefix = path.name[: -len(".tar.gz")]
    elif path.name.endswith(".tgz"):
        expected_prefix = path.name[: -len(".tgz")]
    else:
        raise HistoricalError(
            "frozen shared ridge must be the T007-format .tar.gz archive"
        )
    prefix = expected_prefix + "/"
    required = (
        "artifacts-sha256.json",
        "provenance.json",
        "windows.json",
        "metrics.json",
        "selection.json",
        "gold/test.npy",
        "gold/validation.npy",
        "predictions/SharedRidge/test.npy",
        "predictions/SharedRidge/validation.npy",
        "predictions/LastValue/test.npy",
        "predictions/LastValue/validation.npy",
    )
    blobs: Dict[str, bytes] = {}
    try:
        with tarfile.open(path, "r:gz") as archive:
            members = {member.name: member for member in archive.getmembers()}
            for relative in required:
                member_name = prefix + relative
                member = members.get(member_name)
                if member is None or not member.isfile():
                    problems.append(f"frozen SharedRidge archive is missing {relative}")
                    continue
                handle = archive.extractfile(member)
                if handle is None:
                    problems.append(f"frozen SharedRidge archive cannot read {relative}")
                    continue
                with handle:
                    blobs[relative] = handle.read()
    except (OSError, tarfile.TarError) as exc:
        raise HistoricalError(f"cannot read frozen SharedRidge archive: {exc}") from exc
    if problems:
        raise HistoricalError(
            "frozen SharedRidge archive is incomplete: " + "; ".join(problems),
            problems=problems,
        )
    try:
        archive_manifest = json.loads(blobs["artifacts-sha256.json"].decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise HistoricalError(f"frozen SharedRidge archive manifest is unreadable: {exc}") from exc
    if archive_manifest.get("algorithm") != "sha256":
        raise HistoricalError("frozen SharedRidge archive manifest is not sha256")
    manifest_files = archive_manifest.get("files") or {}
    for relative in required:
        if relative == "artifacts-sha256.json":
            continue
        expected = manifest_files.get(relative)
        actual = _sha256_bytes(blobs[relative])
        if expected != actual:
            problems.append(
                f"frozen SharedRidge internal digest differs for {relative}: "
                f"expected {expected}, got {actual}"
            )

    def obj(relative: str) -> Dict[str, Any]:
        try:
            payload = json.loads(blobs[relative].decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise HistoricalError(
                f"frozen SharedRidge {relative} is unreadable: {exc}"
            ) from exc
        if not isinstance(payload, dict):
            raise HistoricalError(f"frozen SharedRidge {relative} is not an object")
        return payload

    provenance = obj("provenance.json")
    windows = obj("windows.json")
    metrics_saved = obj("metrics.json")
    selection = obj("selection.json")

    fit_identity = fit_data.identity
    expected_node_keys_sha = fit_identity.get("node_keys_sha256")
    data_source_sha = fit_identity.get("source_sha256")
    nodes = int(np.asarray(fit_data.arrays.node_keys).shape[0])
    provenance_expected = {
        "dataset": "r0",
        "mode": "count",
        "nodes": nodes,
        "node_keys_sha256": expected_node_keys_sha,
        "source_sha256": data_source_sha,
        "protocol_version": T007_PROTOCOL_VERSION,
    }
    for field_name, expected in provenance_expected.items():
        if provenance.get(field_name) != expected:
            problems.append(
                f"frozen SharedRidge provenance {field_name} differs: "
                f"saved {provenance.get(field_name)!r}, expected {expected!r}"
            )
    splits = windows.get("splits") or {}
    for field_name, expected in (
        ("train", list(protocol.TRAIN_STARTS)),
        ("validation", list(protocol.VALIDATION_STARTS)),
        ("test", list(protocol.TEST_STARTS)),
    ):
        if splits.get(field_name) != expected:
            problems.append(f"frozen SharedRidge {field_name} split differs")
    if windows.get("input_length") != protocol.INPUT_LENGTH or windows.get("horizon") != protocol.HORIZON:
        problems.append("frozen SharedRidge window length/horizon differs")
    window_by_start = {
        int(entry.get("start")): entry
        for entry in (windows.get("windows") or [])
        if isinstance(entry, Mapping) and entry.get("start") is not None
    }
    for start in [*protocol.TRAIN_STARTS, *protocol.VALIDATION_STARTS, *protocol.TEST_STARTS]:
        entry = window_by_start.get(int(start))
        expected_inputs = list(p01.MONTHS[start : start + p01.INPUT_LENGTH])
        expected_targets = list(
            p01.MONTHS[start + p01.INPUT_LENGTH : start + p01.INPUT_LENGTH + p01.HORIZON]
        )
        if (
            entry is None
            or list(entry.get("input_months", [])) != expected_inputs
            or list(entry.get("target_months", [])) != expected_targets
        ):
            problems.append(
                f"frozen SharedRidge window at start {start} months differ from the T010 grid"
            )
    if selection.get("test_labels_used_for_selection") is not False:
        problems.append("frozen SharedRidge selection reports test label use")
    if (selection.get("shared_ridge") or {}).get("test_labels_used") is not False:
        problems.append("frozen SharedRidge shared_ridge selection reports test label use")

    labels_test = _load_npy_bytes(blobs["gold/test.npy"], "gold/test.npy").astype(np.float64)
    labels_validation = _load_npy_bytes(
        blobs["gold/validation.npy"], "gold/validation.npy"
    ).astype(np.float64)
    shared_test = _load_npy_bytes(
        blobs["predictions/SharedRidge/test.npy"], "SharedRidge/test.npy"
    ).astype(np.float64)
    shared_validation = _load_npy_bytes(
        blobs["predictions/SharedRidge/validation.npy"], "SharedRidge/validation.npy"
    ).astype(np.float64)
    last_test = _load_npy_bytes(
        blobs["predictions/LastValue/test.npy"], "LastValue/test.npy"
    ).astype(np.float64)
    last_validation = _load_npy_bytes(
        blobs["predictions/LastValue/validation.npy"], "LastValue/validation.npy"
    ).astype(np.float64)
    expected_test_targets = np.asarray(report_data.test_targets, dtype=np.float64)
    expected_validation_targets = np.asarray(fit_data.arrays.validation_targets, dtype=np.float64)
    expected_test_inputs = np.asarray(report_data.test_inputs, dtype=np.float64)
    expected_validation_inputs = np.asarray(fit_data.arrays.validation_inputs, dtype=np.float64)
    if labels_test.shape != expected_test_targets.shape or not np.array_equal(labels_test, expected_test_targets):
        problems.append("frozen SharedRidge test label array differs from the T010 test grid")
    if labels_validation.shape != expected_validation_targets.shape or not np.array_equal(
        labels_validation, expected_validation_targets
    ):
        problems.append("frozen SharedRidge validation label array differs from the T010 validation grid")
    if shared_test.shape != labels_test.shape or not np.isfinite(shared_test).all():
        problems.append("frozen SharedRidge test predictions differ in shape or are nonfinite")
    if shared_validation.shape != labels_validation.shape or not np.isfinite(shared_validation).all():
        problems.append("frozen SharedRidge validation predictions differ in shape or are nonfinite")
    expected_last_test = last_value(expected_test_inputs)
    expected_last_validation = last_value(expected_validation_inputs)
    if last_test.shape != expected_last_test.shape or not np.array_equal(last_test, expected_last_test):
        problems.append("frozen SharedRidge LastValue test array differs from T010 last-visible input")
    if last_validation.shape != expected_last_validation.shape or not np.array_equal(
        last_validation, expected_last_validation
    ):
        problems.append("frozen SharedRidge LastValue validation array differs from T010 last-visible input")

    if shared_test.shape == labels_test.shape and shared_validation.shape == labels_validation.shape:
        for split_name, labels_array, shared_array, last_array in (
            ("validation", labels_validation, shared_validation, last_validation),
            ("test", labels_test, shared_test, last_test),
        ):
            saved_split = (metrics_saved.get("methods") or {}).get(split_name) or {}
            for method_name, prediction_array in (
                ("SharedRidge", shared_array),
                ("LastValue", last_array),
            ):
                recomputed = p01_metrics.error_metrics(prediction_array, labels_array)
                saved_metric = saved_split.get(method_name) or {}
                problems.extend(
                    _compare_metric_fields(
                        recomputed, saved_metric, f"metrics.{split_name}.{method_name}"
                    )
                )

    if historical_report is not None:
        saved_report = historical_report.predictions
        if not np.array_equal(shared_test, saved_report["SharedRidge"]):
            problems.append(
                "frozen SharedRidge test predictions differ from the historical report array"
            )
        if not np.array_equal(last_test, saved_report["LastValue"]):
            problems.append(
                "frozen SharedRidge LastValue test predictions differ from the historical report array"
            )

    if problems:
        raise HistoricalError(
            "frozen SharedRidge identity check paused: " + "; ".join(problems[:12]),
            problems=problems,
        )
    metrics_test = (metrics_saved.get("methods") or {}).get("test") or {}
    metrics_validation = (metrics_saved.get("methods") or {}).get("validation") or {}
    identity = {
        "kind": "frozen_t007_sharedridge_archive",
        "archive_sha256": archive_sha,
        "archive_internal_manifest_sha256": _sha256_bytes(blobs["artifacts-sha256.json"]),
        "dataset": "r0",
        "mode": "count",
        "source_sha256": data_source_sha,
        "node_keys_sha256": expected_node_keys_sha,
        "nodes": nodes,
        "protocol_version": T007_PROTOCOL_VERSION,
        "splits": {
            "train": list(protocol.TRAIN_STARTS),
            "validation": list(protocol.VALIDATION_STARTS),
            "test": list(protocol.TEST_STARTS),
        },
        "input_length": protocol.INPUT_LENGTH,
        "horizon": protocol.HORIZON,
        "validation_labels_sha256": report_array_sha256(labels_validation),
        "test_labels_sha256": report_array_sha256(labels_test),
        "validation_prediction_sha256": report_array_sha256(shared_validation),
        "test_prediction_sha256": report_array_sha256(shared_test),
        "selected_lambda": (selection.get("shared_ridge") or {}).get("selected_lambda"),
        "selected_alpha": (selection.get("shared_ridge") or {}).get("selected_alpha"),
        "test_labels_used_for_selection": False,
    }
    receipt = {
        "status": "pass",
        "identity": identity,
        "validation_metrics": {
            key: float(metrics_validation.get("SharedRidge", {}).get(key))
            for key in ("MAE", "MSE", "RMSE")
        },
        "test_metrics": {
            key: float(metrics_test.get("SharedRidge", {}).get(key))
            for key in ("MAE", "MSE", "RMSE")
        },
        "internal_files_verified": len(required) - 1,
        "saved_metrics_recomputed": True,
        "cross_checked_against_historical_report": historical_report is not None,
    }
    return SharedRidgeReference(
        prediction=shared_test,
        validation_prediction=shared_validation,
        identity=identity,
        receipt=receipt,
    )


# ---------------------------------------------------------------------------
# explicit T010-vs-historical data identity comparison
# ---------------------------------------------------------------------------


def compare_historical_to_t010(
    audit: HistoricalAudit,
    *,
    fit_identity: Mapping[str, Any],
    training_rms: Mapping[str, Any],
    masks: Mapping[str, np.ndarray],
) -> HistoricalAudit:
    """Extend the preflight comparison table with the actual T010 data values.

    A source/scale/mask difference is a historical identity conflict and pauses
    the comparison.  It never triggers a historical fit or aggregate substitute.
    """
    findings = _Findings(audit.archive_reference)
    historical_data = audit.run.get("data") or {}
    for field_name in (
        "dataset",
        "mode",
        "model",
        "key_columns",
        "nodes",
        "node_keys_sha256",
        "source_sha256",
        "decoded_months",
        "train_starts",
        "validation_starts",
        "test_starts",
    ):
        findings.compare(
            f"t010_data_match.{field_name}",
            historical_data.get(field_name),
            fit_identity.get(field_name),
            evidence="T007 run.json:data vs T010 preflight fit data",
        )
    historical_rms = (
        (audit.preflight.get("checks") or {}).get("data") or {}
    ).get("training_rms") or {}
    for field_name in ("elements", "months"):
        findings.compare(
            f"t010_data_match.training_rms.{field_name}",
            historical_rms.get(field_name),
            training_rms.get(field_name),
            evidence="T007 preflight training_rms vs T010 preflight training_rms",
        )
    for field_name in ("scale", "square_sum"):
        left = historical_rms.get(field_name)
        right = training_rms.get(field_name)
        equal = (
            isinstance(left, (int, float))
            and isinstance(right, (int, float))
            and math.isclose(float(left), float(right), rel_tol=1e-12, abs_tol=1e-9)
        )
        findings.compare(
            f"t010_data_match.training_rms.{field_name}",
            left,
            right,
            evidence="T007 preflight training_rms vs T010 preflight training_rms",
            equal=equal,
        )
    try:
        saved_masks_raw = artifacts.read_json(audit.run_dir / "graph" / "r0-masks.json")
    except protocol.ProtocolError as exc:
        findings.problems.append(f"cannot read historical graph masks: {exc}")
        saved_masks_raw = {}
    for name, mask in sorted(masks.items()):
        expected = np.asarray(mask)
        raw = saved_masks_raw.get(name)
        if raw is None:
            findings.problems.append(f"historical graph masks omit {name}")
            continue
        saved = np.asarray(raw)
        if saved.dtype == bool and expected.dtype != bool and name == "nonzero_activity_train27":
            equal = saved.shape == expected.shape and np.array_equal(saved, expected > 0)
        else:
            equal = saved.shape == expected.shape and np.array_equal(saved, expected)
        findings.compare(
            f"t010_data_match.mask.{name}", True, True,
            evidence="T007 graph/r0-masks.json vs T010 preflight training mask",
            equal=bool(equal),
        )
    if findings.problems:
        raise HistoricalError(
            "T010 data comparison with historical evidence paused: "
            + "; ".join(findings.problems[:8]),
            problems=findings.problems,
            comparisons=[*audit.comparisons, *findings.comparisons],
            archive_reference=audit.archive_reference,
        )
    audit.comparisons.extend(findings.comparisons)
    return audit
