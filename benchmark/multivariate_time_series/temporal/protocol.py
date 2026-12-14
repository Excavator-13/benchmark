"""Fixed ``P2-effective-training-L6-H3-v3`` constants and stage contracts.

Everything scientific in this package derives from the research-owned v3
protocol when finalized, its immutable v2 and v1 ancestors, and inherited P01
definitions. The ordered documents are identity-bound before evidence can be published.

Nothing in this module imports torch, pandas or psutil: the saved-only checks
must run with only NumPy available.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from benchmark.nograph_baseline import protocol as p01

SCIENTIFIC_VERSION = "P2-effective-training-L6-H3-v3"
REGION_SCIENTIFIC_VERSION = "P2-effective-training-L6-H3-v4-region"
PARAMETRIC_GRU_SCIENTIFIC_VERSION = "P2-effective-training-L6-H3-v5-parametric-gru"
PARAMETRIC_LSTM_SCIENTIFIC_VERSION = "P2-effective-training-L6-H3-v6-t008-lstm"
SCIENTIFIC_VERSIONS: Tuple[str, ...] = (
    SCIENTIFIC_VERSION,
    REGION_SCIENTIFIC_VERSION,
    PARAMETRIC_GRU_SCIENTIFIC_VERSION,
    PARAMETRIC_LSTM_SCIENTIFIC_VERSION,
)
ARTIFACT_FORMAT_VERSION = 2
REPORT_VERSION = 1

#: Ordered scientific documents required by the current execution profile.
P02_PROTOCOL_PATH = p01.REPO_ROOT / "research" / "phases" / "P02" / "protocol-v3.md"
P02_V2_PROTOCOL_PATH = p01.REPO_ROOT / "research" / "phases" / "P02" / "protocol-v2.md"
P02_INHERITED_PROTOCOL_PATH = p01.REPO_ROOT / "research" / "phases" / "P02" / "protocol.md"
P02_REGION_PROTOCOL_PATH = (
    p01.REPO_ROOT / "research" / "phases" / "P02" / "protocol-v4-region.md"
)
P02_REGION_BINDING_PATH = P02_REGION_PROTOCOL_PATH.with_suffix(".binding.json")
P02_PARAMETRIC_GRU_PROTOCOL_PATH = (
    p01.REPO_ROOT / "research" / "phases" / "P02" / "protocol-v5-parametric-gru.md"
)
P02_PARAMETRIC_GRU_BINDING_PATH = P02_PARAMETRIC_GRU_PROTOCOL_PATH.with_suffix(".binding.json")
P02_PARAMETRIC_LSTM_PROTOCOL_PATH = (
    p01.REPO_ROOT / "research" / "phases" / "P02" / "protocol-v6-t008-lstm.md"
)
P02_PARAMETRIC_LSTM_BINDING_PATH = P02_PARAMETRIC_LSTM_PROTOCOL_PATH.with_suffix(".binding.json")
P02_INHERITED_PROTOCOL_SHA256 = "2f583a3a7f771cfe82c36eb8983e37bfadf65c7c1ee62355d97bdae34872a5f2"
P02_V2_PROTOCOL_SHA256 = "c454954e9443cc363ebf94a23809d8ee003ecdc7844b693d38cb5f304db283d0"
P02_PROTOCOL_DOCUMENTS = (
    ("research/phases/P02/protocol-v3.md", P02_PROTOCOL_PATH),
    ("research/phases/P02/protocol-v2.md", P02_V2_PROTOCOL_PATH),
    ("research/phases/P02/protocol.md", P02_INHERITED_PROTOCOL_PATH),
)
#: The region profile extends the same ancestry with its own v4 document.
P02_REGION_PROTOCOL_DOCUMENTS = (
    ("research/phases/P02/protocol-v4-region.md", P02_REGION_PROTOCOL_PATH),
    ("research/phases/P02/protocol-v3.md", P02_PROTOCOL_PATH),
    ("research/phases/P02/protocol-v2.md", P02_V2_PROTOCOL_PATH),
    ("research/phases/P02/protocol.md", P02_INHERITED_PROTOCOL_PATH),
)
P02_PARAMETRIC_GRU_PROTOCOL_DOCUMENTS = (
    ("research/phases/P02/protocol-v5-parametric-gru.md", P02_PARAMETRIC_GRU_PROTOCOL_PATH),
    *P02_PROTOCOL_DOCUMENTS,
)
P02_PARAMETRIC_LSTM_PROTOCOL_DOCUMENTS = (
    ("research/phases/P02/protocol-v6-t008-lstm.md", P02_PARAMETRIC_LSTM_PROTOCOL_PATH),
    ("research/phases/P02/protocol-v5-parametric-gru.md", P02_PARAMETRIC_GRU_PROTOCOL_PATH),
    *P02_PROTOCOL_DOCUMENTS,
)
#: Default ordered document lists per scientific version.  A staged experiment
#: configuration may declare its own ordered list; nothing else registers one.
PROFILE_DOCUMENTS: Mapping[str, Tuple[Tuple[str, Path], ...]] = {
    SCIENTIFIC_VERSION: P02_PROTOCOL_DOCUMENTS,
    REGION_SCIENTIFIC_VERSION: P02_REGION_PROTOCOL_DOCUMENTS,
    PARAMETRIC_GRU_SCIENTIFIC_VERSION: P02_PARAMETRIC_GRU_PROTOCOL_DOCUMENTS,
    PARAMETRIC_LSTM_SCIENTIFIC_VERSION: P02_PARAMETRIC_LSTM_PROTOCOL_DOCUMENTS,
}
PARAMETRIC_PROFILE_MODELS: Mapping[str, str] = {
    PARAMETRIC_GRU_SCIENTIFIC_VERSION: "GRU",
    PARAMETRIC_LSTM_SCIENTIFIC_VERSION: "LSTM",
}
PARAMETRIC_SCIENTIFIC_VERSIONS: Tuple[str, ...] = tuple(PARAMETRIC_PROFILE_MODELS)

MODELS: Tuple[str, ...] = ("GRU", "LSTM")
DATASETS: Tuple[str, ...] = ("r0", "region", "r1", "r2")
MODES: Tuple[str, ...] = ("count",)
PURPOSES: Tuple[str, ...] = ("formal", "development")

#: Operation names; also the argparse subcommands of the public entry point.
OPERATIONS: Tuple[str, ...] = (
    "preflight",
    "fit",
    "select",
    "diagnose",
    "stage",
    "report",
    "recompute",
    "compare",
    "resume",
    "budget-debit",
)

# -- section 3: model and optimization unit ---------------------------------
HIDDEN_SIZE = 32
LAYERS = 1
EPOCHS = 400
TRAIN_WINDOW_COUNT = 19
UPDATES_PER_EPOCH = TRAIN_WINDOW_COUNT
TOTAL_UPDATES = EPOCHS * UPDATES_PER_EPOCH
ADAM_BETAS: Tuple[float, float] = (0.9, 0.999)
ADAM_EPS = 1e-8
WEIGHT_DECAY = 0.0
AMSGRAD = False
GRAD_CLIP_NORM = 1.0
DIAGNOSTIC_EPOCHS: Tuple[int, ...] = (10, 50, 100, 200, 300, 400)
PARAMETER_COUNTS: Mapping[str, int] = {"GRU": 3459, "LSTM": 4579}
LR_CANDIDATES: Tuple[float, ...] = (1e-3, 3e-3)
SEEDS: Tuple[int, ...] = (0, 1, 2)
REPEAT_ROLES: Tuple[str, ...] = ("a", "b")
CANDIDATE_ROLES: Tuple[str, ...] = ("screening", "confirmation")

# -- section 5: learning-validity gates -------------------------------------
LEARNING_TRAIN_REDUCTION = 0.10
LEARNING_VAL_REDUCTION = 0.05
ZERO_MAE_IMPROVEMENT = 0.05
BUDGET_TAIL_EPOCH = 320
BUDGET_TAIL_FULL_EPOCH = 400
BUDGET_TAIL_RELATIVE = 0.01
MIN_PASSING_SEEDS = 2
REQUIRED_SEED_COUNT = 3
REPETITION_TOLERANCE = 1e-6
BUDGET_TAIL_FLOOR = 1e-12

# -- section 6: resource and cost limits ------------------------------------
GIB = 1024**3
MEMORY_STOP_BYTES = 8 * GIB
AVAILABLE_MEMORY_MIN_BYTES = 6 * GIB
DISK_FREE_MIN_BYTES = 5 * GIB
MONITOR_INTERVAL_SECONDS = 5.0
COST_SAMPLE_EPOCHS = 10
COST_SAMPLE_SECONDS = 15 * 60
FIT_SECONDS = 60 * 60
BATCH_SECONDS = 12 * 60 * 60
STEADY_STATE_EPOCHS: Tuple[int, ...] = (6, 7, 8, 9, 10)
COST_RESERVE_FACTOR = 1.3
COST_RESERVE_NOTE = "setup + 2*400*t with a 30% terminal reserve"
MAX_FITS_PER_BLOCK = 7
MAX_BLOCK_FITS = 42

# -- artifact layout (format v2) -------------------------------------------
RUN_DIRECTORY_FILES: Mapping[str, str] = {
    "config": "config.json",
    "command": "command.json",
    "provenance": "provenance.json",
    "status": "status.json",
    "readable_report": "report.json",
    "summary": "summary.md",
    "preprocessing": "preprocessing.json",
    "keys": "keys.npy",
    "months": "months.json",
    "splits": "splits.json",
    "history": "history.json",
    "scores": "scores.json",
    "gradients": "gradients.json",
    "baselines": "baselines.json",
    "fit_diagnostics": "fit-diagnostics.json",
    "masks": "masks.npz",
    "validation_prediction": "validation/prediction.npy",
    "validation_gold": "validation/gold.npy",
    "validation_metrics": "validation/metrics.json",
    "test_prediction": "test/prediction.npy",
    "test_gold": "test/gold.npy",
    "test_windows": "test/windows.json",
    "metrics": "metrics.json",
    "best_weights": "weights/best.pt",
    "last_recovery": "recovery/last.pt",
    "cost": "cost.json",
    "ledger": "ledger.json",
    "selection": "selection.json",
    "diagnostics": "diagnostics.json",
}

#: Arrays whose bytes must be sufficient for an independent recomputation.
RECOMPUTE_ARRAYS: Tuple[str, ...] = (
    "test/prediction.npy",
    "test/gold.npy",
    "validation/prediction.npy",
    "validation/gold.npy",
    "keys.npy",
    "masks.npz",
)

HASH_ALGORITHM = "sha256"


class ProtocolError(ValueError):
    """Raised when a request violates the frozen protocol."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    from . import resources
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            resources.check_stage_budget()
            digest.update(block)
    return digest.hexdigest()


def protocol_document_sha256(path: Path) -> str:
    """Hash Git-normalized UTF-8 protocol bytes across CRLF/LF checkouts."""
    from . import resources
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            resources.check_stage_budget()
            digest.update(block.replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def canonical_json(payload: Any) -> str:
    """Return a stable JSON encoding used for content identities."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def content_sha256(payload: Any) -> str:
    return sha256_bytes(canonical_json(payload).encode("utf-8"))


def protocol_content_sha256() -> Optional[str]:
    """SHA256 of the v3 document or, before finalization, its software identity."""
    if P02_PROTOCOL_PATH.is_file():
        return protocol_document_sha256(P02_PROTOCOL_PATH)
    return content_sha256(protocol_identity_payload())


def documents_for(scientific_version: str) -> Tuple[Tuple[str, Path], ...]:
    """Return the default ordered document list of one scientific version."""
    documents = PROFILE_DOCUMENTS.get(str(scientific_version))
    if documents is None:
        raise ProtocolError(
            f"unknown scientific version {scientific_version!r}; a staged "
            "configuration must declare its ordered protocol documents"
        )
    return documents


def resolve_document(relative_or_absolute: str, *, base: Optional[Path] = None) -> Path:
    """Resolve a declared document path: relative paths are repository-relative."""
    path = Path(relative_or_absolute)
    if path.is_absolute():
        return path
    root = Path(base) if base is not None else p01.REPO_ROOT
    return root / path


def protocol_document_identities(
    *,
    require_v3: bool = False,
    documents: Optional[Sequence[Tuple[str, Path]]] = None,
    pin_inherited: bool = True,
) -> List[Dict[str, str]]:
    """Return the ordered document identities used by this entry."""
    selected = list(documents if documents is not None else P02_PROTOCOL_DOCUMENTS)
    identities: List[Dict[str, str]] = []
    for index, (relative_path, path) in enumerate(selected):
        if not path.is_file():
            if index == 0 and not require_v3:
                identities.append({"path": relative_path, "sha256": "unfinalized"})
                continue
            raise ProtocolError(f"required protocol document is missing: {relative_path}")
        identities.append({"path": relative_path, "sha256": protocol_document_sha256(path)})
    if pin_inherited and documents is None:
        v2 = identities[1]["sha256"]
        if v2 != P02_V2_PROTOCOL_SHA256:
            raise ProtocolError(
                "inherited v2 protocol identity differs from its frozen SHA256: "
                f"expected {P02_V2_PROTOCOL_SHA256}, got {v2}"
            )
        inherited = identities[-1]["sha256"]
        if inherited != P02_INHERITED_PROTOCOL_SHA256:
            raise ProtocolError(
                "inherited v1 protocol identity differs from the research-declared "
                f"SHA256 {P02_INHERITED_PROTOCOL_SHA256}: got {inherited}"
            )
    return identities


def protocol_identity_payload(
    *,
    scientific_version: str = SCIENTIFIC_VERSION,
    documents: Optional[Sequence[Tuple[str, Path]]] = None,
    pin_inherited: bool = True,
) -> Dict[str, Any]:
    return {
        "scientific_version": scientific_version,
        "documents": protocol_document_identities(
            documents=documents, pin_inherited=pin_inherited
        ),
    }


def require_finalized_v3_protocol() -> None:
    """Formal v3 work requires the research-owned immutable protocol document."""
    identities = protocol_document_identities(require_v3=True)
    if identities[0]["sha256"] == "unfinalized":
        raise ProtocolError("formal v3 work requires a finalized protocol-v3.md")


def require_finalized_region_protocol(plan_sha256: str, identity: Mapping[str, Any]) -> None:
    """Check the research-owned freeze of the plan and ordered document hashes."""
    if not P02_REGION_PROTOCOL_PATH.is_file():
        raise ProtocolError("formal region work requires a frozen protocol-v4-region.md")
    with P02_REGION_PROTOCOL_PATH.open(encoding="utf-8") as handle:
        heading = next((line.strip() for line in handle if line.strip()), "")
    if not heading or "草案" in heading or "draft" in heading.casefold():
        raise ProtocolError("formal region work refuses a draft or empty region protocol")
    try:
        binding = json.loads(P02_REGION_BINDING_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ProtocolError(
            f"formal region work requires a frozen binding at {P02_REGION_BINDING_PATH}"
        ) from exc
    expected = {
        "version": 1,
        "plan_sha256": plan_sha256,
        "protocol_identity": {
            "scientific_version": REGION_SCIENTIFIC_VERSION,
            "documents": protocol_document_identities(
                require_v3=True, documents=P02_REGION_PROTOCOL_DOCUMENTS
            ),
        },
    }
    require_finalized_v3_protocol()
    if binding != expected or identity != expected["protocol_identity"]:
        raise ProtocolError("the frozen region protocol binding differs from the plan or its ancestry")


def is_parametric_version(scientific_version: Any) -> bool:
    """Return whether ``scientific_version`` is a registered parametric profile."""
    return str(scientific_version) in PARAMETRIC_PROFILE_MODELS


def parametric_model_for(scientific_version: str) -> str:
    """Return the frozen model architecture bound to a parametric profile."""
    model = PARAMETRIC_PROFILE_MODELS.get(str(scientific_version))
    if model is None:
        raise ProtocolError(f"unsupported parametric scientific version {scientific_version!r}")
    return model


def require_finalized_parametric_protocol(
    scientific_version: str, identity: Mapping[str, Any]
) -> None:
    """Check the research freeze for one parameterized formal profile (v5 GRU or v6 LSTM)."""
    version = str(scientific_version)
    if version == PARAMETRIC_GRU_SCIENTIFIC_VERSION:
        binding_path = P02_PARAMETRIC_GRU_BINDING_PATH
        protocol_docs = P02_PARAMETRIC_GRU_PROTOCOL_DOCUMENTS
        label = "v5"
    elif version == PARAMETRIC_LSTM_SCIENTIFIC_VERSION:
        binding_path = P02_PARAMETRIC_LSTM_BINDING_PATH
        protocol_docs = P02_PARAMETRIC_LSTM_PROTOCOL_DOCUMENTS
        label = "v6"
    else:
        raise ProtocolError(f"unsupported parametric scientific version {scientific_version!r}")
    model = PARAMETRIC_PROFILE_MODELS[version]
    try:
        binding = json.loads(binding_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ProtocolError(
            f"formal {label} work requires a frozen binding at {binding_path}"
        ) from exc
    documents = protocol_document_identities(
        require_v3=True, documents=protocol_docs,
        pin_inherited=False,
    )
    expected_identity = {
        "scientific_version": version,
        "documents": documents,
    }
    expected_plan = {
        "datasets": ["r0", "region", "r1"],
        "mode": "count",
        "model": model,
        "learning_rates": [0.0001, 0.0003, 0.001, 0.003, 0.01],
        "target_epochs": {"minimum": 200, "maximum": 1200},
        "maximum_target_epoch": 1200,
        "continuation": "same-condition-parent-linked",
    }
    if (binding != {"version": 1, "scientific_version": version,
                    "protocol_identity": expected_identity, "allowed_plan": expected_plan}
            or identity != expected_identity):
        raise ProtocolError(f"the {label} research binding differs from its frozen protocol or plan ranges")


def require_finalized_parametric_gru_protocol(identity: Mapping[str, Any]) -> None:
    """Check the research freeze for the parameterized T006 GRU profile."""
    require_finalized_parametric_protocol(PARAMETRIC_GRU_SCIENTIFIC_VERSION, identity)


def validate_protocol_identity(
    provenance: Mapping[str, Any],
    *,
    scientific_version: Optional[str] = None,
    identity: Optional[Mapping[str, Any]] = None,
) -> None:
    """Reject historical or incomplete provenance before saved evidence is used."""
    version = provenance.get("scientific_version")
    expected_version = scientific_version or SCIENTIFIC_VERSION
    if version != expected_version:
        raise ProtocolError(
            f"saved evidence uses scientific version {version!r}; current entry "
            f"requires {expected_version}. For v1 use runner `3bd9fa4` "
            "(run-source baseline `bf5abed8`); v1 evidence cannot be upgraded."
        )
    expected = dict(identity) if identity is not None else protocol_identity_payload()
    actual = (provenance.get("protocol") or {}).get("identity")
    if actual != expected:
        raise ProtocolError(
            "saved evidence is missing or has different ordered protocol document "
            "identities"
        )


def validate_bound_protocol_identity(
    scientific_version: Any,
    identity: Any,
    *,
    artifact: str,
    expected_versions: Optional[Sequence[str]] = None,
) -> None:
    allowed = tuple(expected_versions) if expected_versions is not None else (SCIENTIFIC_VERSION,)
    if scientific_version not in allowed:
        required = (
            list(allowed) if expected_versions is not None else SCIENTIFIC_VERSION
        )
        raise ProtocolError(
            f"{artifact} uses scientific version {scientific_version!r}; current "
            f"entry requires {required}. For v1 use runner `3bd9fa4` "
            "(run-source baseline `bf5abed8`); v1 evidence cannot be upgraded."
        )
    if expected_versions is not None:
        expected = protocol_identity_payload(scientific_version=str(scientific_version))
    else:
        expected = protocol_identity_payload()
    if identity != expected:
        raise ProtocolError(
            f"{artifact} is missing or has changed ordered protocol document identities"
        )


def normalization_scale(square_sum: float, elements: int) -> float:
    """Return ``max(1, sqrt(sum(y^2)/(N*27)))`` from exact float64 sums."""
    if elements <= 0:
        raise ProtocolError("the training-only RMS needs at least one value")
    value = math.sqrt(float(square_sum) / float(elements))
    return max(1.0, value)


def validate_dataset(data_name: str) -> str:
    if data_name not in DATASETS:
        raise ProtocolError(
            f"unsupported dataset {data_name!r}; supported: {list(DATASETS)}"
        )
    return data_name


def validate_mode(mode: str) -> str:
    if mode not in MODES:
        raise ProtocolError(f"unsupported mode {mode!r}; supported: {list(MODES)}")
    return mode


def validate_model(model: str) -> str:
    if model not in MODELS:
        raise ProtocolError(f"unsupported model {model!r}; supported: {list(MODELS)}")
    return model


def validate_purpose(purpose: str) -> str:
    if purpose not in PURPOSES:
        raise ProtocolError(
            f"unsupported purpose {purpose!r}; supported: {list(PURPOSES)}"
        )
    return purpose


def validate_learning_rate(learning_rate: float) -> float:
    for candidate in LR_CANDIDATES:
        if float(learning_rate) == float(candidate):
            return float(learning_rate)
    raise ProtocolError(
        f"learning rate {learning_rate!r} is outside the frozen candidate set "
        f"{list(LR_CANDIDATES)}"
    )


def validate_split() -> None:
    """Reject a mutated P01 main split before any fit or report."""
    p01.validate_split_assertions(p01.MAIN_SPLIT)


def split_payload() -> Dict[str, Any]:
    validate_split()
    definition = p01.MAIN_SPLIT
    return {
        "name": definition.name,
        "fitting_month_count": definition.fitting_month_count,
        "train_starts": list(definition.train_starts),
        "validation_starts": list(definition.validation_starts),
        "test_starts": list(definition.evaluation_starts),
        "omitted_starts": list(definition.omitted_starts),
        "omitted_reasons": {
            str(start): reason
            for start, reason in definition.omitted_reason_map().items()
        },
        "train_target_months": list(
            p01.MAIN_SPLIT.target_months_for("train")
        ),
        "validation_target_months": list(
            p01.MAIN_SPLIT.target_months_for("validation")
        ),
        "test_target_months": list(p01.MAIN_SPLIT.eval_target_months),
        "input_length": p01.INPUT_LENGTH,
        "horizon": p01.HORIZON,
        "months": list(p01.MONTHS),
    }


def train_observation_months() -> Tuple[str, ...]:
    return p01.TRAIN_OBSERVATION_MONTHS


def fit_observation_month_count() -> int:
    """Months needed by the training and validation windows only (0..29)."""
    definition = p01.MAIN_SPLIT
    starts = list(definition.train_starts) + list(definition.validation_starts)
    highest = max(start + p01.INPUT_LENGTH + p01.HORIZON for start in starts)
    return int(highest)


def target_month_multiplicities(starts: Sequence[int]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for start in starts:
        for month in p01.window_target_months(int(start)):
            counts[month] = counts.get(month, 0) + 1
    return counts


@dataclass(frozen=True)
class FitConfig:
    """One immutable trajectory request."""

    model: str = "GRU"
    seed: int = 0
    learning_rate: float = 1e-3
    epochs: int = EPOCHS
    hidden_size: int = HIDDEN_SIZE
    layers: int = LAYERS
    node_chunk: int = 2048
    grad_clip: float = GRAD_CLIP_NORM
    threads: int = 1
    device: str = "cpu"
    diagnostic_epochs: Tuple[int, ...] = DIAGNOSTIC_EPOCHS
    allowed_learning_rates: Tuple[float, ...] = field(default=(), repr=False, compare=False)

    def validate(
        self, tier: Optional[Any] = None,
        allowed_learning_rates: Optional[Sequence[float]] = None,
    ) -> "FitConfig":
        validate_model(self.model)
        if self.device not in {"cpu", "cuda"}:
            raise ProtocolError("device must be 'cpu' or 'cuda'")
        if self.device == "cuda" and not getattr(tier, "allowed_learning_rates", ()):
            raise ProtocolError(
                "CUDA execution is enabled only for a resolved v5 parametric GRU plan or v6 parametric LSTM plan"
            )
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ProtocolError(f"seed must be a nonnegative integer, got {self.seed!r}")
        allowed_rates = tuple(
            allowed_learning_rates
            or self.allowed_learning_rates
            or getattr(tier, "allowed_learning_rates", ())
            or LR_CANDIDATES
        )
        if float(self.learning_rate) not in allowed_rates:
            raise ProtocolError(
                f"learning rate {self.learning_rate!r} is outside the resolved candidate set "
                f"{list(allowed_rates)}"
            )
        if not isinstance(self.epochs, int) or self.epochs <= 0:
            raise ProtocolError(f"epochs must be a positive integer, got {self.epochs!r}")
        if not isinstance(self.hidden_size, int) or self.hidden_size <= 0:
            raise ProtocolError("hidden_size must be a positive integer")
        if not isinstance(self.layers, int) or self.layers <= 0:
            raise ProtocolError("layers must be a positive integer")
        if not isinstance(self.node_chunk, int) or self.node_chunk <= 0:
            raise ProtocolError("node_chunk must be a positive integer")
        if not isinstance(self.grad_clip, (int, float)) or float(self.grad_clip) <= 0:
            raise ProtocolError("grad_clip must be a positive number")
        if not isinstance(self.threads, int) or self.threads != 1:
            raise ProtocolError(
                "this protocol is CPU single-thread only; threads must be 1"
            )
        if tier is None:
            if self.epochs > EPOCHS:
                raise ProtocolError(
                    f"epochs {self.epochs} exceeds the frozen budget of {EPOCHS}"
                )
            if tuple(self.diagnostic_epochs) != DIAGNOSTIC_EPOCHS:
                raise ProtocolError(
                    f"diagnostic epochs are frozen at {list(DIAGNOSTIC_EPOCHS)}"
                )
        else:
            expected_epochs = int(getattr(tier, "epochs"))
            expected_diagnostics = tuple(int(v) for v in getattr(tier, "diagnostic_epochs"))
            if self.epochs != expected_epochs:
                raise ProtocolError(
                    f"epochs {self.epochs} does not match the resolved tier budget "
                    f"{expected_epochs}"
                )
            if tuple(self.diagnostic_epochs) != expected_diagnostics:
                raise ProtocolError(
                    f"diagnostic epochs {list(self.diagnostic_epochs)} do not match the "
                    f"resolved tier diagnostics {list(expected_diagnostics)}"
                )
        return self

    def to_payload(self) -> Dict[str, Any]:
        payload = {
            "model": self.model,
            "seed": int(self.seed),
            "learning_rate": float(self.learning_rate),
            "epochs": int(self.epochs),
            "hidden_size": int(self.hidden_size),
            "layers": int(self.layers),
            "node_chunk": int(self.node_chunk),
            "grad_clip": float(self.grad_clip),
            "threads": int(self.threads),
            "diagnostic_epochs": list(self.diagnostic_epochs),
        }
        # Historical CPU checkpoints and condition digests used no device key.
        if self.device != "cpu":
            payload["device"] = self.device
        return payload

    @classmethod
    def from_payload(
        cls, payload: Mapping[str, Any], *, tier: Optional[Any] = None,
        allowed_learning_rates: Optional[Sequence[float]] = None,
    ) -> "FitConfig":
        return cls(
            model=str(payload["model"]),
            seed=int(payload["seed"]),
            learning_rate=float(payload["learning_rate"]),
            epochs=int(payload["epochs"]),
            hidden_size=int(payload["hidden_size"]),
            layers=int(payload["layers"]),
            node_chunk=int(payload["node_chunk"]),
            grad_clip=float(payload["grad_clip"]),
            threads=int(payload["threads"]),
            device=str(payload.get("device", "cpu")),
            diagnostic_epochs=tuple(int(v) for v in payload["diagnostic_epochs"]),
            allowed_learning_rates=tuple(allowed_learning_rates or ()),
        ).validate(tier=tier, allowed_learning_rates=allowed_learning_rates)

    def deviations(self, tier: Optional[Any] = None) -> List[str]:
        """Return every way this request differs from the resolved controls."""
        found: List[str] = []
        expected_epochs = int(getattr(tier, "epochs")) if tier is not None else EPOCHS
        if self.epochs != expected_epochs:
            found.append(f"epochs={self.epochs} (protocol {expected_epochs})")
        if self.hidden_size != HIDDEN_SIZE:
            found.append(f"hidden_size={self.hidden_size} (protocol {HIDDEN_SIZE})")
        if self.layers != LAYERS:
            found.append(f"layers={self.layers} (protocol {LAYERS})")
        if float(self.grad_clip) != GRAD_CLIP_NORM:
            found.append(f"grad_clip={self.grad_clip} (protocol {GRAD_CLIP_NORM})")
        return found

    @property
    def complete_protocol(self) -> bool:
        return not self.deviations()


def require_formal_controls(config: FitConfig, *, tier: Optional[Any] = None) -> None:
    deviations = config.deviations(tier=tier)
    if deviations:
        raise ProtocolError(
            "formal purpose requires complete protocol controls; deviations: "
            + ", ".join(deviations)
        )
    require_finalized_v3_protocol()


def require_formal_scope(
    dataset: str, model: str, mode: str = "count", *, region: bool = False
) -> None:
    if region:
        if (dataset, model, mode) != ("region", "GRU", "count"):
            raise ProtocolError(
                "formal region scope is restricted to dataset region, mode count and "
                "model GRU"
            )
        return
    if (dataset, model, mode) != ("r0", "GRU", "count"):
        raise ProtocolError(
            "formal v3 scope is restricted to dataset r0, mode count and model GRU"
        )


def resource_controls(purpose: str, limit_bytes: Any = MEMORY_STOP_BYTES) -> Dict[str, Any]:
    """Validate the effective RSS stop before reserving any execution output."""
    validate_purpose(purpose)
    if isinstance(limit_bytes, bool) or not isinstance(limit_bytes, int) or limit_bytes <= 0:
        raise ProtocolError("memory_limit_bytes must be a positive integer")
    if purpose == "formal" and limit_bytes > MEMORY_STOP_BYTES:
        raise ProtocolError("formal RSS stopping line cannot exceed 8 GiB")
    override = limit_bytes != MEMORY_STOP_BYTES
    return {
        "rss_stop_bytes": limit_bytes,
        "protocol_rss_stop_bytes": MEMORY_STOP_BYTES,
        "development_override": purpose == "development" and override,
        "conservative_limit": limit_bytes < MEMORY_STOP_BYTES,
        "complete": not (purpose == "development" and override),
    }


@dataclass(frozen=True)
class Roles:
    """Selection/repetition identity of one trajectory."""

    candidate_role: str = "confirmation"
    repeat_role: str = "a"

    def validate(self) -> "Roles":
        if self.candidate_role not in CANDIDATE_ROLES:
            raise ProtocolError(
                f"candidate role must be one of {list(CANDIDATE_ROLES)}, "
                f"got {self.candidate_role!r}"
            )
        if self.repeat_role not in REPEAT_ROLES:
            raise ProtocolError(
                f"repeat role must be one of {list(REPEAT_ROLES)}, "
                f"got {self.repeat_role!r}"
            )
        return self

    def to_payload(self) -> Dict[str, Any]:
        return {
            "candidate_role": self.candidate_role,
            "repeat_role": self.repeat_role,
        }


def condition_identity(
    config: FitConfig,
    *,
    dataset: str,
    mode: str,
    data_sha256: Optional[str],
    keys_sha256: Optional[str],
    protocol_sha256: Optional[str],
    protocol_documents: Optional[Sequence[Mapping[str, Any]]] = None,
    plan_sha256: Optional[str] = None,
    tier_id: Optional[str] = None,
    tier: Optional[Any] = None,
    scientific_version: Optional[str] = None,
    document_identities: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Return the shared condition identity of an a/b repetition pair.

    ``purpose``, output paths, run IDs and the repetition role are excluded so a
    same-condition a/b pair shares one identity while different seeds, data
    contents, model settings, tiers or protocol contents never do.
    """
    payload: Dict[str, Any] = {
        "scientific_version": scientific_version or SCIENTIFIC_VERSION,
        "dataset": dataset,
        "mode": mode,
        "config": config.to_payload(),
        "data_sha256": data_sha256,
        "keys_sha256": keys_sha256,
        "protocol_sha256": protocol_sha256,
        "protocol_documents": [
            dict(item)
            for item in (
                document_identities
                if document_identities is not None
                else (protocol_documents or protocol_document_identities())
            )
        ],
        "split": split_payload(),
    }
    if plan_sha256 is not None:
        payload["plan_sha256"] = plan_sha256
        payload["tier_id"] = tier_id
        if tier is not None:
            payload["tier"] = {
                "id": str(getattr(tier, "id")),
                "epochs": int(getattr(tier, "epochs")),
                "diagnostic_epochs": [
                    int(value) for value in getattr(tier, "diagnostic_epochs")
                ],
                "tail_start_epoch": int(getattr(tier, "tail_start_epoch")),
                "tail_end_epoch": int(getattr(tier, "tail_end_epoch")),
            }
    return {
        "condition_id": content_sha256(payload),
        "payload": payload,
    }


def summary_statistics(values: Sequence[float]) -> Dict[str, Any]:
    """Return mean / sample standard deviation for a nonempty sequence."""
    numbers = [float(value) for value in values]
    if not numbers:
        return {"mean": None, "sample_sd": None, "count": 0}
    mean = sum(numbers) / len(numbers)
    if len(numbers) < 2:
        sd = 0.0
    else:
        variance = sum((value - mean) ** 2 for value in numbers) / (len(numbers) - 1)
        sd = math.sqrt(variance)
    return {"mean": mean, "sample_sd": sd, "count": len(numbers)}
