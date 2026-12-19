"""Frozen constants, condition matrix and source binding for T010.

The scientific authority is ``research/phases/P02/t010-shared-graph-protocol.md``
(``P2-shared-graph-L6-H3-v1``).  This module deliberately contains no torch or
pandas import, so plan/audit helpers remain cheap and can be used on saved
evidence.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from benchmark.nograph_baseline import protocol as p01

__all__ = [
    "SCIENTIFIC_VERSION",
    "TASK_ID",
    "CHANGE_NAME",
    "ARTIFACT_FORMAT_VERSION",
    "DATASET",
    "MODE",
    "MODEL",
    "METHOD_COSINE",
    "METHOD_SHUFFLED_COSINE",
    "METHODS",
    "MODEL_SEEDS",
    "SHUFFLE_SEEDS",
    "REPEAT_ROLES",
    "FUSION_ALPHAS",
    "EPOCHS",
    "UPDATES_PER_EPOCH",
    "UPDATES",
    "PARAMETER_COUNT",
    "LEARNING_RATE",
    "HIDDEN_SIZE",
    "LAYERS",
    "NODE_CHUNK",
    "GRAD_CLIP_NORM",
    "ADAM_BETAS",
    "ADAM_EPS",
    "WEIGHT_DECAY",
    "AMSGRAD",
    "INPUT_LENGTH",
    "HORIZON",
    "TRAIN_STARTS",
    "VALIDATION_STARTS",
    "TEST_STARTS",
    "TRAIN_OBSERVATION_MONTHS",
    "FIT_OBSERVATION_MONTH_COUNT",
    "FIT_OBSERVATION_MONTHS",
    "CPU_REPEAT_TOLERANCE",
    "CUDA_REPEAT_TOLERANCE",
    "ALLOWED_FORMAL_GPUS",
    "PROTOCOL_DOCUMENTS",
    "PROTOCOL_DOCUMENT_SHA256",
    "T010_PROTOCOL_PATH",
    "Condition",
    "FormalConfig",
    "ProtocolError",
    "condition_matrix",
    "condition_counts",
    "condition_by_id",
    "sample_conditions",
    "validate_method",
    "validate_alpha",
    "validate_model_seed",
    "validate_graph_seed",
    "validate_repeat",
    "sha256_file",
    "canonical_json",
    "content_sha256",
    "protocol_document_sha256",
    "protocol_document_identities",
    "protocol_identity_payload",
    "protocol_content_sha256",
    "source_inventory",
    "package_inventory",
    "source_inventory_id",
    "assert_package_scope",
    "FORMAL_CONFIG",
    "FORMAL_SOURCE_TRAILER",
]


SCIENTIFIC_VERSION = "P2-shared-graph-L6-H3-v1"
TASK_ID = "P02-T010"
CHANGE_NAME = "implement-t010-shared-graph"
ARTIFACT_FORMAT_VERSION = 1

REPO_ROOT = p01.REPO_ROOT
PACKAGE_RELATIVE = "benchmark/multivariate_time_series/shared_graph_comparison"

DATASET = "r0"
MODE = "count"
MODEL = "GRU"
METHOD_COSINE = "cosine"
METHOD_SHUFFLED_COSINE = "shuffled_cosine"
METHODS: Tuple[str, ...] = (METHOD_COSINE, METHOD_SHUFFLED_COSINE)

MODEL_SEEDS: Tuple[int, ...] = (0, 1, 2)
SHUFFLE_SEEDS: Tuple[int, ...] = (0, 1, 2)
REPEAT_ROLES: Tuple[str, ...] = ("a", "b")
FUSION_ALPHAS: Tuple[float, ...] = (0.5, 1.0)

EPOCHS = 400
UPDATES_PER_EPOCH = 19
UPDATES = EPOCHS * UPDATES_PER_EPOCH
PARAMETER_COUNT = 3459
LEARNING_RATE = 1e-3
HIDDEN_SIZE = 32
LAYERS = 1
NODE_CHUNK = 2048
GRAD_CLIP_NORM = 1.0
ADAM_BETAS: Tuple[float, float] = (0.9, 0.999)
ADAM_EPS = 1e-8
WEIGHT_DECAY = 0.0
AMSGRAD = False

INPUT_LENGTH = p01.INPUT_LENGTH
HORIZON = p01.HORIZON
TRAIN_STARTS: Tuple[int, ...] = tuple(p01.MAIN_SPLIT.train_starts)
VALIDATION_STARTS: Tuple[int, ...] = tuple(p01.MAIN_SPLIT.validation_starts)
TEST_STARTS: Tuple[int, ...] = tuple(p01.MAIN_SPLIT.evaluation_starts)
TRAIN_OBSERVATION_MONTHS: Tuple[str, ...] = tuple(p01.TRAIN_OBSERVATION_MONTHS)
FIT_OBSERVATION_MONTH_COUNT = 30
FIT_OBSERVATION_MONTHS: Tuple[str, ...] = tuple(p01.MONTHS[:FIT_OBSERVATION_MONTH_COUNT])

CPU_REPEAT_TOLERANCE = 1e-6
CUDA_REPEAT_TOLERANCE = 1e-4
ALLOWED_FORMAL_GPUS: Tuple[str, ...] = (
    "NVIDIA GeForce RTX 2080 Ti",
    "NVIDIA GeForce RTX 3080",
)
GIB = 1024**3
CUMULATIVE_SECONDS = 8 * 60 * 60
SAMPLE_EPOCHS = 10
SAMPLE_SECONDS = 15 * 60
FIT_SECONDS = 60 * 60
RSS_STOP_BYTES = 8 * GIB
AVAILABLE_MEMORY_BYTES = 6 * GIB
DISK_FREE_BYTES = 5 * GIB
MONITOR_INTERVAL_SECONDS = 5.0
PROJECTION_RESERVE_FACTOR = 1.3
PROJECTION_STEADY_EPOCHS: Tuple[int, ...] = (6, 7, 8, 9, 10)

T010_PROTOCOL_PATH = (
    REPO_ROOT / "research" / "phases" / "P02" / "t010-shared-graph-protocol.md"
)
T007_PROTOCOL_PATH = (
    REPO_ROOT / "research" / "phases" / "P02" / "t007-published-graph-protocol.md"
)
P02_PROTOCOL_PATH = REPO_ROOT / "research" / "phases" / "P02" / "protocol.md"
P01_PROTOCOL_PATH = REPO_ROOT / "research" / "phases" / "P01" / "protocol.md"

#: Active document first, then the frozen ancestry it explicitly relies on.
PROTOCOL_DOCUMENTS: Tuple[Tuple[str, Path], ...] = (
    ("research/phases/P02/t010-shared-graph-protocol.md", T010_PROTOCOL_PATH),
    ("research/phases/P02/t007-published-graph-protocol.md", T007_PROTOCOL_PATH),
    ("research/phases/P02/protocol.md", P02_PROTOCOL_PATH),
    ("research/phases/P01/protocol.md", P01_PROTOCOL_PATH),
)
PROTOCOL_DOCUMENT_SHA256: Mapping[str, str] = {
    "research/phases/P02/t010-shared-graph-protocol.md": (
        "1f4ef44b60fe15c77ff8e94f777e04028e617615632a57d73bdff55bb3d07c21"
    ),
    "research/phases/P02/t007-published-graph-protocol.md": (
        "cddb6239053c9062491575dee2695df8c39981d6ac311dd854ff39c27f72fea4"
    ),
    "research/phases/P02/protocol.md": (
        "2f583a3a7f771cfe82c36eb8983e37bfadf65c7c1ee62355d97bdae34872a5f2"
    ),
    "research/phases/P01/protocol.md": (
        "b510beb0da9a482507072f78282d06bcf9dc93c3758dd7f16b1f8c326ba1d61a"
    ),
}

#: Frozen T009 inputs.  Kept here because the preflight comparison and the
#: future report need the same task-local value.
T009_RUN_ID = "p02-t009-occupation-20261107-01"
T009_ARTIFACTS_MANIFEST_SHA256 = (
    "6ada13a59b76ac0452481141be8126ce8fa308129eb33a12c31941a995de7f88"
)
T009_EDGE_INDEX_ARRAY_SHA256 = (
    "66e602bd11f70a841b7be8707fd50e5496610c634762555360b7069e04cf436c"
)
T009_EDGE_SCORE_ARRAY_SHA256 = (
    "c9256d0ec3634a90ce1119900490bd0b7bdc11dc7059a495b792d146801e27c9"
)
T009_SKILLS_ARRAY_SHA256 = (
    "fad2a9c9ca561c05498e6cd76c4fe6c7d10108792c9187234ac21f9ba10ee59f"
)
T009_NODES = 2335
T009_UNDIRECTED_EDGES = 17629
T009_DIRECTED_EDGES = 35258

FORMAL_SOURCE_TRAILER = "t010-shared-graph-comparison"


class ProtocolError(ValueError):
    """Raised when a request or evidence violates the T010 protocol."""


# ---------------------------------------------------------------------------
# canonical hashing and frozen document binding
# ---------------------------------------------------------------------------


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
    """Hash Git-normalized UTF-8 bytes, independent of checkout line endings."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block.replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def protocol_document_identities() -> List[Dict[str, str]]:
    identities: List[Dict[str, str]] = []
    for relative, path in PROTOCOL_DOCUMENTS:
        if not path.is_file():
            raise ProtocolError(f"frozen protocol document is missing: {relative}")
        digest = protocol_document_sha256(path)
        expected = PROTOCOL_DOCUMENT_SHA256.get(relative)
        if expected is None or digest != expected:
            raise ProtocolError(
                f"protocol document {relative} differs from its frozen SHA256: "
                f"expected {expected}, got {digest}"
            )
        identities.append({"path": relative, "sha256": digest})
    return identities


def protocol_identity_payload() -> Dict[str, Any]:
    return {
        "scientific_version": SCIENTIFIC_VERSION,
        "task_id": TASK_ID,
        "change": CHANGE_NAME,
        "documents": protocol_document_identities(),
    }


def protocol_content_sha256() -> str:
    return content_sha256(protocol_identity_payload())


# ---------------------------------------------------------------------------
# condition matrix
# ---------------------------------------------------------------------------


def validate_method(method: str) -> str:
    if method not in METHODS:
        raise ProtocolError(
            f"unsupported T010 method {method!r}; supported: {list(METHODS)}"
        )
    return method


def validate_alpha(method: str, alpha: Any) -> float:
    validate_method(method)
    try:
        value = float(alpha)
    except (TypeError, ValueError) as exc:
        raise ProtocolError(f"alpha must be a finite number, got {alpha!r}") from exc
    if not math.isfinite(value) or value not in FUSION_ALPHAS:
        raise ProtocolError(
            f"{method} fusion strength {alpha!r} is outside {list(FUSION_ALPHAS)}"
        )
    return value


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


def validate_graph_seed(method: str, graph_seed: Optional[Any]) -> Optional[int]:
    validate_method(method)
    if method == METHOD_SHUFFLED_COSINE:
        if graph_seed is None or isinstance(graph_seed, bool) or not isinstance(graph_seed, int):
            raise ProtocolError(
                "a shuffled cosine control requires one of the frozen graph seeds"
            )
        if graph_seed not in SHUFFLE_SEEDS:
            raise ProtocolError(
                f"graph seed {graph_seed!r} is outside {list(SHUFFLE_SEEDS)}"
            )
        return int(graph_seed)
    if graph_seed is not None:
        raise ProtocolError(f"{method} is not parameterized by a shuffle graph seed")
    return None


@dataclass(frozen=True)
class Condition:
    """One formal T010 trajectory condition."""

    method: str
    alpha: float
    model_seed: int
    repeat: str
    graph_seed: Optional[int] = None
    dataset: str = DATASET

    def validate(self) -> "Condition":
        if self.dataset != DATASET:
            raise ProtocolError(
                f"T010 has only the r0/count formal scope, got dataset {self.dataset!r}"
            )
        validate_method(self.method)
        validate_alpha(self.method, self.alpha)
        validate_model_seed(self.model_seed)
        validate_repeat(self.repeat)
        validate_graph_seed(self.method, self.graph_seed)
        return self

    @property
    def epochs(self) -> int:
        return EPOCHS

    @property
    def updates(self) -> int:
        return UPDATES

    @property
    def is_cosine(self) -> bool:
        return self.method == METHOD_COSINE

    @property
    def uses_graph(self) -> bool:
        return True

    @property
    def graph_seed_or_none(self) -> Optional[int]:
        return self.graph_seed

    def label(self) -> str:
        if self.method == METHOD_SHUFFLED_COSINE:
            return f"{self.method}-g{self.graph_seed}-a{self.alpha:g}"
        return f"{self.method}-a{self.alpha:g}"

    def predict_key(self) -> str:
        """Key for a per-seed prediction without the independent repeat."""
        if self.method == METHOD_SHUFFLED_COSINE:
            return (
                f"{self.method}-g{self.graph_seed}-a{self.alpha:g}-s{self.model_seed}"
            )
        return f"{self.method}-a{self.alpha:g}-s{self.model_seed}"

    def npz_key(self) -> str:
        prefix = "repeat-b-" if self.repeat == "b" else ""
        return prefix + self.predict_key()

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
            "node_chunk": NODE_CHUNK,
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
        seed = f"-g{self.graph_seed}" if self.method == METHOD_SHUFFLED_COSINE else ""
        return (
            f"{self.method}{seed}-a{self.alpha:g}-s{self.model_seed}-{self.repeat}"
        )


def _assert_unique(conditions: Sequence[Condition]) -> None:
    seen: Dict[Tuple[Any, ...], Condition] = {}
    for condition in conditions:
        key = (
            condition.method,
            condition.alpha,
            condition.model_seed,
            condition.graph_seed,
            condition.repeat,
        )
        if key in seen:
            raise ProtocolError(f"duplicate T010 condition {key}")
        seen[key] = condition


def condition_matrix(dataset: Any = DATASET) -> List[Condition]:
    """Enumerate the exact 48 new trajectories; no historical control is included."""
    if dataset != DATASET:
        raise ProtocolError(
            f"unsupported T010 dataset {dataset!r}; T010 formal scope is r0/count only"
        )
    conditions: List[Condition] = []
    for model_seed in MODEL_SEEDS:
        for repeat in REPEAT_ROLES:
            for alpha in FUSION_ALPHAS:
                conditions.append(
                    Condition(METHOD_COSINE, alpha, model_seed, repeat)
                )
                for graph_seed in SHUFFLE_SEEDS:
                    conditions.append(
                        Condition(
                            METHOD_SHUFFLED_COSINE,
                            alpha,
                            model_seed,
                            repeat,
                            graph_seed,
                        )
                    )
    for condition in conditions:
        condition.validate()
    _assert_unique(conditions)
    if len(conditions) != 48:
        raise ProtocolError(f"T010 matrix must contain 48 conditions, got {len(conditions)}")
    return conditions


def condition_counts() -> Dict[str, Any]:
    matrix = condition_matrix()
    return {
        "total": len(matrix),
        "main_a": sum(condition.repeat == "a" for condition in matrix),
        "repeat_b": sum(condition.repeat == "b" for condition in matrix),
        "cosine_a": sum(
            condition.method == METHOD_COSINE and condition.repeat == "a"
            for condition in matrix
        ),
        "cosine_b": sum(
            condition.method == METHOD_COSINE and condition.repeat == "b"
            for condition in matrix
        ),
        "shuffled_a": sum(
            condition.method == METHOD_SHUFFLED_COSINE and condition.repeat == "a"
            for condition in matrix
        ),
        "shuffled_b": sum(
            condition.method == METHOD_SHUFFLED_COSINE and condition.repeat == "b"
            for condition in matrix
        ),
    }


def condition_by_id(condition_id: str) -> Condition:
    for condition in condition_matrix():
        if condition.condition_id() == condition_id:
            return condition
    raise ProtocolError(f"condition id {condition_id!r} is not in the formal T010 matrix")


def sample_conditions() -> List[Condition]:
    """The two frozen model-seed 0, alpha=1, a cost samples."""
    return [
        Condition(METHOD_COSINE, 1.0, 0, "a"),
        Condition(METHOD_SHUFFLED_COSINE, 1.0, 0, "a", 0),
    ]


# ---------------------------------------------------------------------------
# formal configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FormalConfig:
    """One exact formal request; every field is a frozen scientific setting."""

    dataset: str = DATASET
    mode: str = MODE
    model: str = MODEL
    input_length: int = INPUT_LENGTH
    horizon: int = HORIZON
    hidden_size: int = HIDDEN_SIZE
    layers: int = LAYERS
    epochs: int = EPOCHS
    updates: int = UPDATES
    updates_per_epoch: int = UPDATES_PER_EPOCH
    learning_rate: float = LEARNING_RATE
    grad_clip_norm: float = GRAD_CLIP_NORM
    node_chunk: int = NODE_CHUNK
    parameter_count: int = PARAMETER_COUNT
    optimizer: str = "Adam"
    adam_betas: Tuple[float, float] = ADAM_BETAS
    adam_eps: float = ADAM_EPS
    weight_decay: float = WEIGHT_DECAY
    amsgrad: bool = AMSGRAD
    device: str = "cuda"
    precision: str = "fp32"
    amp: bool = False
    tf32: bool = False
    deterministic_algorithms: bool = True
    cudnn_deterministic: bool = True
    model_seeds: Tuple[int, ...] = MODEL_SEEDS
    alphas: Tuple[float, ...] = FUSION_ALPHAS
    shuffle_seeds: Tuple[int, ...] = SHUFFLE_SEEDS
    allowed_gpus: Tuple[str, ...] = ALLOWED_FORMAL_GPUS
    dataset_only: bool = True
    no_learnable_alpha: bool = True
    no_historical_parent: bool = True

    def validate(self) -> "FormalConfig":
        expected = FormalConfig()
        for descriptor in fields(self):
            name = descriptor.name
            left = getattr(self, name)
            right = getattr(expected, name)
            if _plain(left) != _plain(right):
                raise ProtocolError(
                    f"formal T010 configuration differs at {name}: "
                    f"expected {right!r}, got {left!r}"
                )
        if self.device != "cuda":
            raise ProtocolError("formal T010 fitting requires CUDA FP32")
        return self

    def as_dict(self) -> Dict[str, Any]:
        return {descriptor.name: _plain(getattr(self, descriptor.name)) for descriptor in fields(self)}

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "FormalConfig":
        known = {descriptor.name for descriptor in fields(cls)}
        unknown = sorted(set(payload) - known)
        if unknown:
            raise ProtocolError(f"unsupported formal T010 setting(s): {unknown}")
        values = dict(payload)
        for name in ("adam_betas", "model_seeds", "alphas", "shuffle_seeds", "allowed_gpus"):
            if name in values and isinstance(values[name], list):
                values[name] = tuple(values[name])
        config = cls(**values)
        return config.validate()


def _plain(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    if isinstance(value, list):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    return value


FORMAL_CONFIG: Dict[str, Any] = FormalConfig().as_dict()


# ---------------------------------------------------------------------------
# task-local source inventory
# ---------------------------------------------------------------------------


def _package_root() -> Path:
    return REPO_ROOT / PACKAGE_RELATIVE


def _is_ignored_inventory_path(path: Path) -> bool:
    return "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"} or path.name == ".DS_Store"


def package_inventory(
    repo_root: Optional[Path] = None, *, include_tests: bool = True
) -> List[Dict[str, str]]:
    """Return content entries for every T010 implementation/test file present."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    package = root / PACKAGE_RELATIVE
    if not package.is_dir():
        raise ProtocolError(f"T010 package directory is missing: {package}")
    entries: List[Dict[str, str]] = []
    for path in sorted(package.rglob("*")):
        if not path.is_file() or _is_ignored_inventory_path(path):
            continue
        relative = path.relative_to(root).as_posix()
        if not is_package_path(relative):
            raise ProtocolError(f"source inventory escaped the T010 package: {relative}")
        if not include_tests and is_test_path(relative):
            continue
        entries.append({"path": relative, "sha256": sha256_file(path)})
    return entries


def is_test_path(relative: str) -> bool:
    parts = Path(relative).parts
    return len(parts) > 1 and parts[-2] == "tests"


def dependency_inventory(repo_root=None):
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    directories = ('benchmark/multivariate_time_series/temporal', 'benchmark/nograph_baseline',
                   'benchmark/occupation_skill_graph')
    return [{'path': path.relative_to(root).as_posix(), 'sha256': sha256_file(path)}
            for directory in directories for path in sorted((root / directory).glob('*.py'))]


def is_package_path(path: str | Path) -> bool:
    candidate = Path(path).as_posix().lstrip("./")
    return candidate == PACKAGE_RELATIVE or candidate.startswith(PACKAGE_RELATIVE + "/")


def assert_package_scope(paths: Iterable[str | Path], *, repo_root: Optional[Path] = None) -> None:
    """Refuse any implementation/test path outside the task-local package."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    problems: List[str] = []
    for value in paths:
        path = Path(value)
        if path.is_absolute():
            try:
                relative = path.relative_to(root).as_posix()
            except ValueError:
                problems.append(str(value))
                continue
        else:
            relative = path.as_posix()
        if not is_package_path(relative):
            problems.append(relative)
    if problems:
        raise ProtocolError(
            "T010 implementation and test files must stay inside "
            f"{PACKAGE_RELATIVE}/: {problems[:10]}"
        )


def source_inventory(
    repo_root: Optional[Path] = None, *, include_tests: bool = False
) -> List[Dict[str, str]]:
    return package_inventory(repo_root, include_tests=include_tests)


def source_inventory_id(
    repo_root: Optional[Path] = None, *, include_tests: bool = False
) -> str:
    return content_sha256(
        {
            "scope": "task-local T010 package source files",
            "include_tests": bool(include_tests),
            "files": package_inventory(repo_root, include_tests=include_tests),
        }
    )
