"""Frozen constants and stage contracts for ``P2-published-graph-L6-H3-v1``.

Every scientific value in this package derives from
``research/phases/P02/t007-published-graph-protocol.md`` (T007 protocol) and the
P02/P01 documents it inherits.  The module deliberately imports no torch, pandas
or psutil so saved-evidence checks can run with NumPy alone.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from benchmark.multivariate_time_series.temporal import protocol as t006_protocol
from benchmark.nograph_baseline import protocol as p01

__all__ = [
    "SCIENTIFIC_VERSION",
    "TASK_ID",
    "CHANGE_NAME",
    "ARTIFACT_FORMAT_VERSION",
    "DATASETS",
    "METHODS",
    "METHOD_SELF",
    "METHOD_PUBLISHED",
    "METHOD_SHUFFLED",
    "MODEL",
    "MODE",
    "LEARNING_RATE",
    "HIDDEN_SIZE",
    "LAYERS",
    "EPOCHS_BY_DATASET",
    "UPDATES_BY_DATASET",
    "MODEL_SEEDS",
    "SHUFFLE_SEEDS",
    "REPEAT_ROLES",
    "FUSION_ALPHAS",
    "SELF_ALPHA",
    "PARAMETER_COUNT",
    "TRAIN_STARTS",
    "VALIDATION_STARTS",
    "TEST_STARTS",
    "INPUT_LENGTH",
    "HORIZON",
    "FIT_OBSERVATION_MONTHS",
    "TRAIN_OBSERVATION_MONTHS",
    "CPU_REPEAT_TOLERANCE",
    "CUDA_REPEAT_TOLERANCE",
    "BENEFIT_MIN_SEED_FRACTION",
    "BENEFIT_MIN_MEDIAN",
    "RMSE_DEGRADATION_LIMIT",
    "COST_LIMITS",
    "RESOURCE_LIMITS",
    "CONDITIONS_PER_DATASET",
    "Condition",
    "ProtocolError",
    "T007_PROTOCOL_PATH",
    "P02_PROTOCOL_PATH",
    "P01_PROTOCOL_PATH",
    "COVERAGE_DIR",
    "coverage_bundle_path",
    "datasets",
    "condition_matrix",
    "condition_counts",
    "condition_by_id",
    "validate_dataset",
    "validate_method",
    "validate_alpha",
    "validate_graph_seed",
    "validate_repeat",
    "validate_model_seed",
    "epochs_for",
    "updates_for",
    "sha256_file",
    "canonical_json",
    "content_sha256",
    "protocol_document_identities",
    "protocol_identity_payload",
    "protocol_content_sha256",
    "split_payload",
    "run_limits",
    "gib",
]

SCIENTIFIC_VERSION = "P2-published-graph-L6-H3-v1"
TASK_ID = "P02-T007"
CHANGE_NAME = "add-published-graph-comparison"
ARTIFACT_FORMAT_VERSION = 1

REPO_ROOT = p01.REPO_ROOT

T007_PROTOCOL_PATH = REPO_ROOT / "research" / "phases" / "P02" / "t007-published-graph-protocol.md"
P02_PROTOCOL_PATH = REPO_ROOT / "research" / "phases" / "P02" / "protocol.md"
P01_PROTOCOL_PATH = REPO_ROOT / "research" / "phases" / "P01" / "protocol.md"

#: Ordered ancestry of the T007 scientific version.
PROTOCOL_DOCUMENTS: Tuple[Tuple[str, Path], ...] = (
    ("research/phases/P02/t007-published-graph-protocol.md", T007_PROTOCOL_PATH),
    ("research/phases/P02/protocol.md", P02_PROTOCOL_PATH),
    ("research/phases/P01/protocol.md", P01_PROTOCOL_PATH),
)
#: The inherited P02/P01 documents are pinned; T007 itself is the active protocol.
INHERITED_PROTOCOL_SHA256: Mapping[str, str] = {
    "research/phases/P02/protocol.md": t006_protocol.P02_INHERITED_PROTOCOL_SHA256,
}

DATASETS: Tuple[str, ...] = ("r0", "region", "r1")
MODE = "count"
MODEL = "GRU"
METHOD_SELF = "self"
METHOD_PUBLISHED = "published"
METHOD_SHUFFLED = "shuffled"
METHODS: Tuple[str, ...] = (METHOD_SELF, METHOD_PUBLISHED, METHOD_SHUFFLED)

LEARNING_RATE = 1e-3
HIDDEN_SIZE = 32
LAYERS = 1
GRAD_CLIP_NORM = 1.0
ADAM_BETAS: Tuple[float, float] = (0.9, 0.999)
ADAM_EPS = 1e-8
WEIGHT_DECAY = 0.0
AMSGRAD = False
UPDATES_PER_EPOCH = 19
PARAMETER_COUNT = 3459

EPOCHS_BY_DATASET: Mapping[str, int] = {"r0": 400, "region": 600, "r1": 600}
UPDATES_BY_DATASET: Mapping[str, int] = {
    dataset: epochs * UPDATES_PER_EPOCH for dataset, epochs in EPOCHS_BY_DATASET.items()
}

MODEL_SEEDS: Tuple[int, ...] = (0, 1, 2)
SHUFFLE_SEEDS: Tuple[int, ...] = (0, 1, 2)
REPEAT_ROLES: Tuple[str, ...] = ("a", "b")
SELF_ALPHA = 0.0
FUSION_ALPHAS: Tuple[float, ...] = (0.5, 1.0)

TRAIN_STARTS: Tuple[int, ...] = tuple(p01.MAIN_SPLIT.train_starts)
VALIDATION_STARTS: Tuple[int, ...] = tuple(p01.MAIN_SPLIT.validation_starts)
TEST_STARTS: Tuple[int, ...] = tuple(p01.MAIN_SPLIT.evaluation_starts)
INPUT_LENGTH = p01.INPUT_LENGTH
HORIZON = p01.HORIZON
TRAIN_OBSERVATION_MONTHS: Tuple[str, ...] = tuple(p01.TRAIN_OBSERVATION_MONTHS)

#: Months a fit may decode: through the last validation target (index 0..29).
FIT_OBSERVATION_MONTH_COUNT = t006_protocol.fit_observation_month_count()
FIT_OBSERVATION_MONTHS: Tuple[str, ...] = tuple(p01.MONTHS[:FIT_OBSERVATION_MONTH_COUNT])

CPU_REPEAT_TOLERANCE = 1e-6
CUDA_REPEAT_TOLERANCE = 1e-4

#: P02 section 5 benefit rule.
BENEFIT_MIN_SEED_FRACTION = (2, 3)
BENEFIT_MIN_MEDIAN = 0.01
RMSE_DEGRADATION_LIMIT = 0.01
BENEFIT_REFERENCE = "LastValue"

#: T007 protocol section 4 planning limits.
GIB = 1024**3
COST_LIMITS: Mapping[str, Any] = {
    "group_seconds": {"r0": 8 * 3600, "region": 48 * 3600, "r1": 68 * 3600},
    "cumulative_seconds": 124 * 3600,
    "fit_seconds": 60 * 60,
    "sample_seconds": 15 * 60,
    "sample_epochs": 10,
    "steady_state_epochs": (6, 7, 8, 9, 10),
    "reserve_factor": 1.3,
    "cumulative_reserve_note": "remaining fits plus 30% for report, recompute and other overhead",
}
RESOURCE_LIMITS: Mapping[str, Any] = {
    "available_memory_bytes": 6 * GIB,
    "disk_free_bytes": 5 * GIB,
    "rss_stop_bytes": 8 * GIB,
    "monitor_interval_seconds": 5.0,
    "single_thread": True,
}

#: Published coverage bundles from the T006 baseline follow-up.
COVERAGE_DIR = (
    REPO_ROOT / "research" / "analyses" / "p02-t006-baseline-followup-20261205-01"
)
COVERAGE_BUNDLES: Mapping[str, str] = {
    "r0": "r0-neighbors.npz",
    "region": "region-neighbors.npz",
    "r1": "r1-neighbors.npz",
}
COVERAGE_DEFINITION_ID = "p1-count-L6-H3-context-qualified-nonself-endpoints-v1"

#: Published graph source identity (checked when the source is the protocol path).
PUBLISHED_GRAPH_ROWS: Mapping[str, int] = {
    "r0": 60804,
    "region": 218840,
    "r1": 200736,
}
PUBLISHED_GRAPH_SHA256: Mapping[str, str] = {
    "r0": "c49bc2ecfddd24ddc7a6c6654fdc7bf2e908820139a987f99a115c11b583aa5b",
    "region": "c0bed3290be3691fbb07c4834c96e8d567e1f54cdfb2120d8a0846a86b64d87c",
    "r1": "68a510bbf6afc8ab660e7246681296fe69f9784bd6c8bbc046234444aecc72fa",
}
PUBLISHED_NODES: Mapping[str, int] = {"r0": 2335, "region": 16345, "r1": 32690}
PUBLISHED_COVERED_NODES: Mapping[str, int] = {"r0": 314, "region": 2185, "r1": 3756}

DDS_ALGORITHM = "context-local-directed-double-edge-swap"
DDS_VERSION = "dds-v2"
DDS_ACCEPT_FACTOR = 10
DDS_ATTEMPT_LIMIT_FACTOR = 500
DDS_PROPOSAL_BATCH = 4096


class ProtocolError(ValueError):
    """Raised when a request violates the frozen T007 protocol."""


def gib(value: float) -> float:
    return float(value) * GIB


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def content_sha256(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def protocol_document_sha256(path: Path) -> str:
    """Hash Git-normalized UTF-8 bytes so CRLF checkouts share an identity."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block.replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def protocol_document_identities() -> List[Dict[str, str]]:
    identities: List[Dict[str, str]] = []
    for index, (relative, path) in enumerate(PROTOCOL_DOCUMENTS):
        if not path.is_file():
            if index == 0:
                raise ProtocolError(
                    "formal T007 work requires the frozen protocol document "
                    f"{relative}"
                )
            raise ProtocolError(f"required inherited protocol document is missing: {relative}")
        digest = protocol_document_sha256(path)
        pinned = INHERITED_PROTOCOL_SHA256.get(relative)
        if pinned is not None and digest != pinned:
            raise ProtocolError(
                f"inherited protocol {relative} differs from its research-declared "
                f"SHA256: expected {pinned}, got {digest}"
            )
        identities.append({"path": relative, "sha256": digest})
    return identities


def protocol_content_sha256() -> str:
    return protocol_document_sha256(T007_PROTOCOL_PATH)


def protocol_identity_payload() -> Dict[str, Any]:
    return {
        "scientific_version": SCIENTIFIC_VERSION,
        "documents": protocol_document_identities(),
    }


def validate_dataset(dataset: str) -> str:
    if dataset not in DATASETS:
        raise ProtocolError(
            f"unsupported T007 dataset {dataset!r}; supported: {list(DATASETS)}"
        )
    return dataset


def validate_method(method: str) -> str:
    if method not in METHODS:
        raise ProtocolError(
            f"unsupported T007 method {method!r}; supported: {list(METHODS)}"
        )
    return method


def validate_alpha(method: str, alpha: Any) -> float:
    validate_method(method)
    try:
        value = float(alpha)
    except (TypeError, ValueError) as exc:
        raise ProtocolError(f"alpha must be a finite number, got {alpha!r}") from exc
    if not math.isfinite(value):
        raise ProtocolError(f"alpha must be finite, got {alpha!r}")
    if method == METHOD_SELF and value != SELF_ALPHA:
        raise ProtocolError("the self branch has the single frozen fusion strength 0")
    if method in (METHOD_PUBLISHED, METHOD_SHUFFLED) and value not in FUSION_ALPHAS:
        raise ProtocolError(
            f"{method} fusion strength {value!r} is outside {list(FUSION_ALPHAS)}"
        )
    return value


def validate_graph_seed(method: str, graph_seed: Optional[Any]) -> Optional[int]:
    validate_method(method)
    if method == METHOD_SHUFFLED:
        if graph_seed is None:
            raise ProtocolError("a shuffled control requires one of the DDS v2 graph seeds")
        if int(graph_seed) not in SHUFFLE_SEEDS:
            raise ProtocolError(
                f"graph seed {graph_seed!r} is outside {list(SHUFFLE_SEEDS)}"
            )
        return int(graph_seed)
    if graph_seed is not None:
        raise ProtocolError(f"{method} is not parameterized by a shuffle graph seed")
    return None


def validate_model_seed(seed: Any) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ProtocolError(f"model seed must be an integer, got {seed!r}")
    if seed not in MODEL_SEEDS:
        raise ProtocolError(f"model seed {seed!r} is outside {list(MODEL_SEEDS)}")
    return seed


def validate_repeat(repeat: str) -> str:
    if repeat not in REPEAT_ROLES:
        raise ProtocolError(
            f"repeat role must be one of {list(REPEAT_ROLES)}, got {repeat!r}"
        )
    return repeat


def epochs_for(dataset: str) -> int:
    validate_dataset(dataset)
    return int(EPOCHS_BY_DATASET[dataset])


def updates_for(dataset: str) -> int:
    validate_dataset(dataset)
    return int(UPDATES_BY_DATASET[dataset])


@dataclass(frozen=True)
class Condition:
    """One formal T007 trajectory condition."""

    dataset: str
    method: str
    alpha: float
    model_seed: int
    repeat: str
    graph_seed: Optional[int] = None

    def validate(self) -> "Condition":
        validate_dataset(self.dataset)
        validate_method(self.method)
        validate_alpha(self.method, self.alpha)
        validate_model_seed(self.model_seed)
        validate_repeat(self.repeat)
        validate_graph_seed(self.method, self.graph_seed)
        return self

    @property
    def epochs(self) -> int:
        return epochs_for(self.dataset)

    @property
    def updates(self) -> int:
        return updates_for(self.dataset)

    @property
    def is_self(self) -> bool:
        return self.method == METHOD_SELF

    @property
    def uses_graph(self) -> bool:
        return self.method in (METHOD_PUBLISHED, METHOD_SHUFFLED)

    def label(self) -> str:
        if self.method == METHOD_SHUFFLED:
            return f"{self.method}-g{self.graph_seed}-a{self.alpha:g}"
        return f"{self.method}-a{self.alpha:g}"

    def identity_payload(self) -> Dict[str, Any]:
        return {
            "scientific_version": SCIENTIFIC_VERSION,
            "dataset": self.dataset,
            "mode": MODE,
            "model": MODEL,
            "method": self.method,
            "alpha": float(self.alpha),
            "model_seed": int(self.model_seed),
            "graph_seed": self.graph_seed,
            "repeat": self.repeat,
            "learning_rate": LEARNING_RATE,
            "epochs": self.epochs,
            "updates": self.updates,
            "hidden_size": HIDDEN_SIZE,
            "layers": LAYERS,
            "grad_clip_norm": GRAD_CLIP_NORM,
            "input_length": INPUT_LENGTH,
            "horizon": HORIZON,
            "train_starts": list(TRAIN_STARTS),
            "validation_starts": list(VALIDATION_STARTS),
            "test_starts": list(TEST_STARTS),
            "train_observation_months": list(TRAIN_OBSERVATION_MONTHS),
        }

    def condition_id(self) -> str:
        return content_sha256(self.identity_payload())

    def slug(self) -> str:
        seed = f"-g{self.graph_seed}" if self.graph_seed is not None else ""
        return (
            f"{self.dataset}-{self.method}{seed}-a{self.alpha:g}"
            f"-s{self.model_seed}-{self.repeat}"
        )


def condition_matrix(dataset: str) -> List[Condition]:
    """Enumerate the complete 54-trajectory matrix for one granularity."""
    validate_dataset(dataset)
    conditions: List[Condition] = []
    for seed in MODEL_SEEDS:
        for repeat in REPEAT_ROLES:
            conditions.append(
                Condition(dataset, METHOD_SELF, SELF_ALPHA, seed, repeat)
            )
            for alpha in FUSION_ALPHAS:
                conditions.append(
                    Condition(dataset, METHOD_PUBLISHED, alpha, seed, repeat)
                )
                for graph_seed in SHUFFLE_SEEDS:
                    conditions.append(
                        Condition(
                            dataset, METHOD_SHUFFLED, alpha, seed, repeat, graph_seed
                        )
                    )
    _assert_unique(conditions)
    return conditions


def _assert_unique(conditions: Sequence[Condition]) -> None:
    seen: Dict[Tuple[Any, ...], Condition] = {}
    for condition in conditions:
        key = (
            condition.dataset,
            condition.method,
            condition.alpha,
            condition.model_seed,
            condition.graph_seed,
            condition.repeat,
        )
        if key in seen:
            raise ProtocolError(f"duplicate T007 condition {key}")
        seen[key] = condition


def condition_counts(dataset: Optional[str] = None) -> Dict[str, Any]:
    """Return the expected cohort sizes for one granularity or all of them."""
    datasets = [validate_dataset(dataset)] if dataset else list(DATASETS)
    per_dataset = 0
    total = 0
    for name in datasets:
        count = len(condition_matrix(name))
        per_dataset = count if dataset else per_dataset
        total += count
    return {
        "per_dataset": per_dataset if dataset else None,
        "datasets": {name: len(condition_matrix(name)) for name in datasets},
        "total": total,
        "main_a": total // 2,
    }


def condition_by_id(dataset: str, condition_id: str) -> Condition:
    for condition in condition_matrix(dataset):
        if condition.condition_id() == condition_id:
            return condition
    raise ProtocolError(
        f"condition id {condition_id!r} is not part of the formal {dataset} matrix"
    )


CONDITIONS_PER_DATASET = 54


def coverage_bundle_path(dataset: str) -> Path:
    validate_dataset(dataset)
    return COVERAGE_DIR / COVERAGE_BUNDLES[dataset]


def split_payload() -> Dict[str, Any]:
    return t006_protocol.split_payload()


def run_limits(dataset: str) -> Dict[str, Any]:
    validate_dataset(dataset)
    return {
        "group_seconds": int(COST_LIMITS["group_seconds"][dataset]),
        "cumulative_seconds": int(COST_LIMITS["cumulative_seconds"]),
        "fit_seconds": int(COST_LIMITS["fit_seconds"]),
        "sample_seconds": int(COST_LIMITS["sample_seconds"]),
        "sample_epochs": int(COST_LIMITS["sample_epochs"]),
        "steady_state_epochs": [int(v) for v in COST_LIMITS["steady_state_epochs"]],
        "reserve_factor": float(COST_LIMITS["reserve_factor"]),
        "rss_stop_bytes": int(RESOURCE_LIMITS["rss_stop_bytes"]),
        "available_memory_bytes": int(RESOURCE_LIMITS["available_memory_bytes"]),
        "disk_free_bytes": int(RESOURCE_LIMITS["disk_free_bytes"]),
        "monitor_interval_seconds": float(RESOURCE_LIMITS["monitor_interval_seconds"]),
        "single_thread": bool(RESOURCE_LIMITS["single_thread"]),
    }
