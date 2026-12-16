"""T012 v2 protocol constants, fixed matrix and configuration contract.

The module is pure Python (no torch/pandas) so saved-evidence verification can
run in a minimal NumPy environment.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .. import artifacts as t008_artifacts
from .. import protocol as t008_protocol

SCIENTIFIC_VERSION = "P2-EvolveGCNH-ablation-L6-H3-v2"
SCHEMA_VERSION = 1
CONFIG_SCHEMA_VERSION = 1
ARTIFACT_FORMAT_VERSION = 1
REPORT_VERSION = 1
REPORT_PROTOCOL = "T012-v2-saved-report"

PROTOCOL_REL = "research/phases/P02/t012-evolvegcnh-protocol.md"
PROTOCOL_PATH = t008_artifacts.repo_root() / PROTOCOL_REL

GRAINS: Tuple[str, ...] = ("r0", "region", "r1")
MODES: Tuple[str, ...] = ("count",)
MODEL = "EvolveGCNH"
PURPOSES: Tuple[str, ...] = ("formal", "fixture")
DEVICES: Tuple[str, ...] = ("cpu", "cuda")
BRANCHES: Tuple[str, ...] = ("A", "B", "C")
MODEL_SEEDS: Tuple[int, ...] = (0, 1, 2)
C_GRAPH_SEEDS: Tuple[int, ...] = (0, 1, 2)
REPEAT_ROLES: Tuple[str, ...] = ("a", "b")

GRAIN_LEARNING_RATES: Mapping[str, float] = {"r0": 0.003, "region": 0.01, "r1": 0.01}
FROZEN_EPOCHS = 500
FROZEN_SAMPLE_EPOCHS = 10
UPDATES_PER_EPOCH = 1
TRAJECTORY_COUNT = 18
A_TRAJECTORY_COUNT = 15
B_TRAJECTORY_COUNT = 3
UPDATES_PER_GRAIN = TRAJECTORY_COUNT * FROZEN_EPOCHS * UPDATES_PER_EPOCH
TAIL_START_EPOCH = 400
TAIL_END_EPOCH = 500
FIXTURE_DEFAULT_EPOCHS = 12
FIXTURE_MIN_SAMPLE_EPOCHS = 5

LEARNING_TRAIN_REDUCTION = 0.10
LEARNING_VAL_REDUCTION = 0.05
ZERO_MAE_IMPROVEMENT = 0.05
TAIL_RELATIVE = 0.01
TAIL_FLOOR = 1e-12
MIN_PASSING_SEEDS = 2
REQUIRED_SEED_COUNT = 3
REPETITION_TOLERANCE_CPU = 1e-6
REPETITION_TOLERANCE_CUDA = 1e-4
REPLAY_TOLERANCE_CPU = 1e-6
REPLAY_TOLERANCE_CUDA = 1e-4
GAIN_MIN = 0.01
RMSE_DEGRADATION_MAX = 0.01
RECOMPUTE_TOLERANCE = 1e-12

STEADY_EPOCHS_FORMAL: Tuple[int, ...] = (6, 7, 8, 9, 10)
REPORT_RESERVE_FACTOR = 1.30
COST_FACTOR = 2.0
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1e-8
WEIGHT_DECAY = 0.0
GRAD_CLIP_NORM = 1.0
THREADS = 1

FORMAL_ROOT = t008_artifacts.repo_root() / "research" / "runs"
FIXTURE_ROOT = t008_artifacts.repo_root() / "scratch" / "t012-evolvegcnh-ablation"
FIXTURE_DELIVERY_ROOT = t008_artifacts.repo_root() / "research" / "analyses" / "p02-t012-fixture-delivery"
FIXTURE_DELIVERY_REL = "research/analyses/p02-t012-fixture-delivery"

SESSION_SCHEMA_VERSION = 1
SESSION_FILE = "ledger.json"
LIMITS_HISTORY_FILE = "limits-history.json"
ENV_SEGMENTS_FILE = "environment-segments.jsonl"
MIGRATIONS_FILE = "migrations.jsonl"
PAUSES_DIR = "pauses"

# Delivery-tree relative paths (canonical, path-independent evidence).
DELIVERY_FILES: Mapping[str, str] = {
    "config": "config.json",
    "plan": "plan.json",
    "preflight": "preflight.json",
    "graphs": "graphs.json",
    "ledger": SESSION_FILE,
    "limits_history": LIMITS_HISTORY_FILE,
    "cost_sample": "cost-sample.json",
    "pair_gate": "pair-gate.json",
    "selection": "selection.json",
    "report": "report/report.json",
    "report_manifest": "report/artifacts-sha256.json",
    "recompute": "report/recompute.json",
}

RUN_FILES: Mapping[str, str] = {
    "config": "config.json",
    "matrix": "matrix.json",
    "identity": "identity.json",
    "history": "history.json",
    "scores": "scores.json",
    "baselines": "baselines.json",
    "preprocessing": "preprocessing.json",
    "fit_diagnostics": "fit-diagnostics.json",
    "gradients": "gradients.json",
    "epoch_diagnostics": "epoch-diagnostics.json",
    "metrics": "metrics.json",
    "init_digest": "init-digest.json",
    "status": "status.json",
    "provenance": "provenance.json",
    "command": "command.json",
    "billing": "billing.json",
    "timing": "epoch-timing.json",
    "best_weights": "weights/best.pt",
    "last_recovery": "recovery/last.pt",
    "arrays": "arrays.npz",
    "graph_audit": "graph/audit.json",
    "graph_exec_edges": "graph/exec_edges.npy",
    "graph_edges": "graph/nonself_edges.npy",
    "graph_coverage": "graph/coverage.npy",
    "graph_source_edges": "graph/source_edges.npy",
}


class T012Error(ValueError):
    """Protocol / configuration violation (exit code 2)."""


class T012Paused(RuntimeError):
    """A phase stopped cleanly and recorded a machine-readable pause reason."""

    def __init__(self, reason: str, detail: Optional[Mapping[str, Any]] = None):
        super().__init__(reason)
        self.reason = str(reason)
        self.detail = dict(detail or {})

    def payload(self) -> Dict[str, Any]:
        return {"paused": True, "reason": self.reason, "detail": self.detail}


class T012Blocked(T012Paused):
    """A gate denied progress (exit code 4 with the same payload contract)."""


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def canonical_json(payload: Any) -> str:
    return t008_protocol.canonical_json(payload)


def content_sha256(payload: Any) -> str:
    return t008_protocol.content_sha256(payload)


def sha256_bytes(data: bytes) -> str:
    return t008_protocol.sha256_bytes(data)


def sha256_file(path: Path) -> str:
    return t008_protocol.sha256_file(Path(path))


def _document_identity() -> List[Dict[str, str]]:
    if not PROTOCOL_PATH.is_file():
        raise T012Error(f"missing T012 protocol document: {PROTOCOL_PATH}")
    return [
        {
            "path": PROTOCOL_REL,
            "sha256": t008_protocol.protocol_document_sha256(PROTOCOL_PATH),
        }
    ]


def protocol_identity_payload() -> Dict[str, Any]:
    return {"scientific_version": SCIENTIFIC_VERSION, "documents": _document_identity()}


def protocol_identity_sha256() -> str:
    return content_sha256(protocol_identity_payload())


def validate_scientific_version(value: Any) -> str:
    if value != SCIENTIFIC_VERSION:
        raise T012Error(
            f"scientific_version must be {SCIENTIFIC_VERSION!r}, got {value!r} "
            "(T008 artefacts are not T012 evidence)"
        )
    return SCIENTIFIC_VERSION


def validate_grain(grain: Any) -> str:
    if grain not in GRAINS:
        raise T012Error(f"grain must be one of {list(GRAINS)}, got {grain!r}")
    return str(grain)


def learning_rate_for_grain(grain: str) -> float:
    validate_grain(grain)
    return float(GRAIN_LEARNING_RATES[grain])


@dataclass(frozen=True)
class TrajectorySpec:
    grain: str
    model_seed: int
    repeat_role: str
    branch: str
    graph_seed: Optional[int]
    learning_rate: float
    epochs: int

    @property
    def branch_label(self) -> str:
        return self.branch if self.graph_seed is None else f"{self.branch}{self.graph_seed}"

    @property
    def trajectory_id(self) -> str:
        return f"{self.repeat_role}-s{self.model_seed}-{self.branch_label}"

    @property
    def graph_mode(self) -> str:
        return {"A": "no_edge", "B": "real", "C": "shuffled"}[self.branch]

    @property
    def shuffle_seed(self) -> Optional[int]:
        return self.graph_seed if self.branch == "C" else None

    @property
    def is_sampled(self) -> bool:
        return (
            self.repeat_role == "a"
            and self.model_seed == 0
            and self.branch in {"A", "B"}
        ) or (
            self.repeat_role == "a"
            and self.model_seed == 0
            and self.branch == "C"
            and self.graph_seed == 0
        )

    def payload(self) -> Dict[str, Any]:
        return {
            "trajectory_id": self.trajectory_id,
            "grain": self.grain,
            "model_seed": int(self.model_seed),
            "repeat_role": self.repeat_role,
            "branch": self.branch,
            "graph_seed": self.graph_seed,
            "branch_label": self.branch_label,
            "graph_mode": self.graph_mode,
            "shuffle_seed": self.shuffle_seed,
            "learning_rate": float(self.learning_rate),
            "epochs": int(self.epochs),
            "updates": int(self.epochs) * UPDATES_PER_EPOCH,
            "is_sampled": bool(self.is_sampled),
        }


def trajectory_specs(
    grain: str,
    *,
    purpose: str = "formal",
    epochs: Optional[int] = None,
) -> Tuple[TrajectorySpec, ...]:
    """Resolve the frozen 15 a + 3 b matrix for one grain."""
    validate_grain(grain)
    if purpose not in PURPOSES:
        raise T012Error(f"purpose must be one of {list(PURPOSES)}, got {purpose!r}")
    if purpose == "formal":
        target = FROZEN_EPOCHS
        if epochs is not None and int(epochs) != FROZEN_EPOCHS:
            raise T012Error(
                f"formal T012 freezes epochs={FROZEN_EPOCHS}; cannot override with {epochs!r}"
            )
    else:
        target = int(epochs) if epochs is not None else FIXTURE_DEFAULT_EPOCHS
        if target < FIXTURE_MIN_SAMPLE_EPOCHS + 1:
            raise T012Error(
                f"fixture epochs must be at least {FIXTURE_MIN_SAMPLE_EPOCHS + 1}, got {target}"
            )
        if target > FROZEN_EPOCHS:
            raise T012Error(f"fixture epochs cannot exceed {FROZEN_EPOCHS}, got {target}")
    lr = float(GRAIN_LEARNING_RATES[grain])
    specs: List[TrajectorySpec] = []
    branches = ("A", "B", "C0", "C1", "C2")
    for seed in MODEL_SEEDS:
        for label in branches:
            if label.startswith("C"):
                branch, graph_seed = "C", int(label[1:])
            else:
                branch, graph_seed = label, None
            specs.append(
                TrajectorySpec(grain, seed, "a", branch, graph_seed, lr, target)
            )
    for label in ("A", "B", "C0"):
        if label.startswith("C"):
            branch, graph_seed = "C", int(label[1:])
        else:
            branch, graph_seed = label, None
        specs.append(TrajectorySpec(grain, 0, "b", branch, graph_seed, lr, target))
    if len(specs) != TRAJECTORY_COUNT:
        raise T012Error(f"resolved matrix must contain {TRAJECTORY_COUNT} trajectories")
    return tuple(specs)


def sampled_trajectory_ids(specs: Sequence[TrajectorySpec]) -> Tuple[str, ...]:
    ids = tuple(spec.trajectory_id for spec in specs if spec.is_sampled)
    if len(ids) != 3:
        raise T012Error(f"expected three sampled a trajectories, got {ids}")
    return ids


def repeated_pair_ids(specs: Sequence[TrajectorySpec]) -> Tuple[Tuple[str, str], ...]:
    pairs: List[Tuple[str, str]] = []
    for label in ("A", "B", "C0"):
        a = [
            s
            for s in specs
            if s.repeat_role == "a" and s.branch_label == label and s.model_seed == 0
        ]
        b = [
            s
            for s in specs
            if s.repeat_role == "b" and s.branch_label == label and s.model_seed == 0
        ]
        if len(a) != 1 or len(b) != 1:
            raise T012Error(f"missing designated pair for branch {label}")
        pairs.append((a[0].trajectory_id, b[0].trajectory_id))
    return tuple(pairs)


def tail_start_for_epochs(epochs: int) -> int:
    return max(1, int(math.floor(0.8 * int(epochs))))


@dataclass(frozen=True)
class Limits:
    time_seconds: Optional[float] = None
    ram_bytes: Optional[int] = None
    vram_bytes: Optional[int] = None
    disk_bytes: Optional[int] = None
    spend_seconds: Optional[float] = None

    LIMIT_FIELDS = (
        "time_seconds",
        "ram_bytes",
        "vram_bytes",
        "disk_bytes",
        "spend_seconds",
    )

    def validate(self) -> "Limits":
        for name in ("time_seconds", "spend_seconds"):
            value = getattr(self, name)
            if value is not None:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise T012Error(f"limits.{name} must be numeric, got {value!r}")
                if not math.isfinite(float(value)) or float(value) <= 0:
                    raise T012Error(f"limits.{name} must be finite and > 0")
        for name in ("ram_bytes", "vram_bytes", "disk_bytes"):
            value = getattr(self, name)
            if value is not None:
                if isinstance(value, bool) or not isinstance(value, int):
                    raise T012Error(f"limits.{name} must be an integer byte count, got {value!r}")
                if value <= 0:
                    raise T012Error(f"limits.{name} must be > 0")
        return self

    def applicable_missing(self, device: str) -> List[str]:
        missing: List[str] = []
        for name in ("time_seconds", "ram_bytes", "disk_bytes", "spend_seconds"):
            if getattr(self, name) is None:
                missing.append(name)
        if device == "cuda" and self.vram_bytes is None:
            missing.append("vram_bytes")
        return missing

    def applicable_payload(self, device: str) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "time_seconds": self.time_seconds,
            "ram_bytes": self.ram_bytes,
            "disk_bytes": self.disk_bytes,
            "spend_seconds": self.spend_seconds,
        }
        if device == "cuda":
            payload["vram_bytes"] = self.vram_bytes
        return payload

    def payload(self) -> Dict[str, Any]:
        return {name: getattr(self, name) for name in self.LIMIT_FIELDS}

    @classmethod
    def from_payload(cls, payload: Any) -> "Limits":
        if payload is None:
            return cls()
        if not isinstance(payload, Mapping):
            raise T012Error("limits must be a JSON object")
        unknown = sorted(set(payload) - set(cls.LIMIT_FIELDS))
        if unknown:
            raise T012Error(f"unknown limits field(s) {unknown}")
        return cls(
            time_seconds=payload.get("time_seconds"),
            ram_bytes=payload.get("ram_bytes"),
            vram_bytes=payload.get("vram_bytes"),
            disk_bytes=payload.get("disk_bytes"),
            spend_seconds=payload.get("spend_seconds"),
        ).validate()


CONFIG_FIELDS: Tuple[str, ...] = (
    "schema_version",
    "scientific_version",
    "grain",
    "purpose",
    "device",
    "output_root",
    "demand_path",
    "graph_path",
    "coverage_path",
    "limits",
    "epochs",
    "sample_epochs",
    "published_inputs",
)
# Names that would silently change the frozen comparison if accepted in config.
FROZEN_OVERRIDE_FIELDS: Tuple[str, ...] = (
    "learning_rate",
    "learning_rates",
    "seeds",
    "model_seeds",
    "branches",
    "matrix",
    "graph_seeds",
    "tail_start_epoch",
    "tail_end_epoch",
    "updates",
    "updates_per_epoch",
    "grad_clip",
    "adam_betas",
    "weight_decay",
    "diagnostic_epochs",
    "bootstrap",
)
FIXTURE_FIELDS: Tuple[str, ...] = ("epochs", "sample_epochs")


@dataclass(frozen=True)
class AblationConfig:
    schema_version: int
    scientific_version: str
    grain: str
    purpose: str
    device: str
    output_root: str
    demand_path: Optional[str]
    graph_path: Optional[str]
    coverage_path: Optional[str]
    limits: Limits
    epochs: int
    sample_epochs: int
    published_inputs: bool = False
    source_config_path: Optional[str] = None

    # -- resolved helpers -------------------------------------------------
    @property
    def output_dir(self) -> Path:
        return Path(self.output_root)

    @property
    def tail_start_epoch(self) -> int:
        return tail_start_for_epochs(self.epochs)

    @property
    def tail_end_epoch(self) -> int:
        return int(self.epochs)

    @property
    def learning_rate(self) -> float:
        return learning_rate_for_grain(self.grain)

    @property
    def steady_epochs(self) -> Tuple[int, ...]:
        start = int(self.sample_epochs) - 4
        return tuple(range(max(1, start), int(self.sample_epochs) + 1))

    @property
    def ledger_path(self) -> Path:
        return self.output_dir / SESSION_FILE

    @property
    def limits_history_path(self) -> Path:
        return self.output_dir / LIMITS_HISTORY_FILE

    def fit_arrays_path(self) -> Optional[Path]:
        return Path(self.demand_path) if self.demand_path else None

    def graph_source_path(self) -> Optional[Path]:
        return Path(self.graph_path) if self.graph_path else None

    def coverage_bundle_path(self) -> Optional[Path]:
        return Path(self.coverage_path) if self.coverage_path else None

    def missing_limits(self) -> List[str]:
        return self.limits.applicable_missing(self.device)

    def snapshot(self) -> Dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "scientific_version": self.scientific_version,
            "grain": self.grain,
            "purpose": self.purpose,
            "device": self.device,
            "output_root": self.output_root,
            "demand_path": self.demand_path,
            "graph_path": self.graph_path,
            "coverage_path": self.coverage_path,
            "limits": self.limits.payload(),
            "epochs": int(self.epochs),
            "sample_epochs": int(self.sample_epochs),
            "published_inputs": bool(self.published_inputs),
        }

    def science_snapshot(self) -> Dict[str, Any]:
        """Fields that define the fixed comparison; excludes where it runs."""
        return {
            "scientific_version": self.scientific_version,
            "grain": self.grain,
            "purpose": self.purpose,
            "epochs": int(self.epochs),
            "sample_epochs": int(self.sample_epochs),
            "published_inputs": bool(self.published_inputs),
        }

    def to_payload(self) -> Dict[str, Any]:
        payload = self.snapshot()
        payload["protocol_identity"] = protocol_identity_payload()
        payload["plan"] = plan_payload(self)
        return payload

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any], *, base_dir: Optional[Path] = None) -> "AblationConfig":
        if not isinstance(payload, Mapping):
            raise T012Error("T012 configuration must be a JSON object")
        unknown = sorted(set(payload) - set(CONFIG_FIELDS))
        frozen = [name for name in FROZEN_OVERRIDE_FIELDS if name in payload]
        if frozen:
            raise T012Error(
                f"configuration attempts to override frozen T012 condition(s): {frozen}"
            )
        if unknown:
            raise T012Error(f"unknown configuration field(s) {unknown}")
        required = ("schema_version", "scientific_version", "grain", "purpose", "device", "output_root")
        missing = [name for name in required if name not in payload]
        if missing:
            raise T012Error(f"configuration is missing required field(s) {missing}")
        if isinstance(payload["schema_version"], bool) or payload["schema_version"] != CONFIG_SCHEMA_VERSION:
            raise T012Error(
                f"unsupported T012 configuration schema_version {payload['schema_version']!r}"
            )
        validate_scientific_version(payload["scientific_version"])
        grain = validate_grain(payload["grain"])
        purpose = payload["purpose"]
        if purpose not in PURPOSES:
            raise T012Error(f"purpose must be one of {list(PURPOSES)}, got {purpose!r}")
        device = payload["device"]
        if device not in DEVICES:
            raise T012Error(f"device must be one of {list(DEVICES)}, got {device!r}")
        output_root = payload["output_root"]
        if not isinstance(output_root, str) or not output_root.strip():
            raise T012Error("output_root must be a nonempty path string")
        root_path = Path(output_root).expanduser()
        if not root_path.is_absolute():
            root_path = (base_dir or Path.cwd()) / root_path
        root_path = root_path.resolve()
        _validate_output_root(root_path, purpose)

        epochs = payload.get("epochs")
        if epochs is not None:
            if isinstance(epochs, bool) or not isinstance(epochs, int):
                raise T012Error("epochs must be an integer")
        sample_epochs = payload.get("sample_epochs")
        if sample_epochs is not None:
            if isinstance(sample_epochs, bool) or not isinstance(sample_epochs, int):
                raise T012Error("sample_epochs must be an integer")
        if purpose == "formal":
            if epochs is not None and int(epochs) != FROZEN_EPOCHS:
                raise T012Error(
                    f"formal T012 freezes epochs={FROZEN_EPOCHS}; got {epochs}"
                )
            if sample_epochs is not None and int(sample_epochs) != FROZEN_SAMPLE_EPOCHS:
                raise T012Error(
                    f"formal T012 freezes sample_epochs={FROZEN_SAMPLE_EPOCHS}; got {sample_epochs}"
                )
            target_epochs = FROZEN_EPOCHS
            target_sample = FROZEN_SAMPLE_EPOCHS
        else:
            target_epochs = int(epochs) if epochs is not None else FIXTURE_DEFAULT_EPOCHS
            target_sample = (
                int(sample_epochs)
                if sample_epochs is not None
                else min(FROZEN_SAMPLE_EPOCHS, max(FIXTURE_MIN_SAMPLE_EPOCHS, target_epochs - 2))
            )
            if target_epochs < FIXTURE_MIN_SAMPLE_EPOCHS + 1:
                raise T012Error(
                    f"fixture epochs must be at least {FIXTURE_MIN_SAMPLE_EPOCHS + 1}"
                )
            if target_epochs > FROZEN_EPOCHS:
                raise T012Error(f"fixture epochs cannot exceed {FROZEN_EPOCHS}")
            if target_sample < FIXTURE_MIN_SAMPLE_EPOCHS or target_sample > target_epochs:
                raise T012Error(
                    f"fixture sample_epochs must be in [{FIXTURE_MIN_SAMPLE_EPOCHS}, {target_epochs}]"
                )
        published = payload.get("published_inputs", purpose == "formal")
        if not isinstance(published, bool):
            raise T012Error("published_inputs must be a boolean")
        if purpose == "formal" and not published:
            raise T012Error("formal T012 requires published_inputs=true")
        if purpose == "fixture" and published:
            raise T012Error("fixture execution cannot use published_inputs=true")

        def _optional_path(name: str) -> Optional[str]:
            value = payload.get(name)
            if value is None:
                return None
            if not isinstance(value, str) or not value.strip():
                raise T012Error(f"{name} must be a nonempty path string or null")
            p = Path(value).expanduser()
            if not p.is_absolute():
                p = (base_dir or Path.cwd()) / p
            return str(p.resolve())

        limits = Limits.from_payload(payload.get("limits"))
        return cls(
            schema_version=CONFIG_SCHEMA_VERSION,
            scientific_version=SCIENTIFIC_VERSION,
            grain=grain,
            purpose=str(purpose),
            device=str(device),
            output_root=str(root_path),
            demand_path=_optional_path("demand_path"),
            graph_path=_optional_path("graph_path"),
            coverage_path=_optional_path("coverage_path"),
            limits=limits,
            epochs=int(target_epochs),
            sample_epochs=int(target_sample),
            published_inputs=bool(published),
        ).validate()

    def validate(self) -> "AblationConfig":
        validate_scientific_version(self.scientific_version)
        validate_grain(self.grain)
        _validate_output_root(self.output_dir, self.purpose)
        if self.learning_rate != GRAIN_LEARNING_RATES[self.grain]:
            raise T012Error("learning rate does not match the frozen grain value")
        specs = trajectory_specs(self.grain, purpose=self.purpose, epochs=self.epochs)
        if len(specs) != TRAJECTORY_COUNT:
            raise T012Error("resolved trajectory matrix is not the frozen 18 trajectories")
        if any(spec.epochs != self.epochs for spec in specs):
            raise T012Error("resolved trajectory epochs disagree with configuration")
        return self

    @classmethod
    def load(cls, path: Path) -> "AblationConfig":
        target = Path(path)
        if not target.is_file():
            raise T012Error(f"T012 configuration file is missing: {target}")
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise T012Error(f"{target}: configuration is not valid JSON: {exc}") from exc
        return cls.from_payload(payload, base_dir=target.resolve().parent)

    def to_json(self) -> str:
        return json.dumps(self.to_payload(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _validate_output_root(root: Path, purpose: str) -> None:
    repo = t008_artifacts.repo_root()
    if purpose == "fixture":
        forbidden = (
            repo / "research" / "runs",
            repo / "experiments_archive",
            repo / "dataset",
            repo / "benchmark",
        )
        for parent in forbidden:
            if _is_within(root, parent):
                raise T012Error(
                    f"fixture output root {root} must not be inside the formal tree {parent}"
                )
        if root in {repo / "research", repo / "research" / "runs", repo / "experiments_archive", repo / "dataset"}:
            raise T012Error(f"fixture output root {root} is a protected formal tree")
    else:
        if not _is_within(root, repo / "research" / "runs"):
            raise T012Error(
                f"formal T012 output root must live under {repo / 'research' / 'runs'}: {root}"
            )


def plan_payload(config: AblationConfig) -> Dict[str, Any]:
    specs = trajectory_specs(config.grain, purpose=config.purpose, epochs=config.epochs)
    base: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "scientific_version": SCIENTIFIC_VERSION,
        "protocol_identity": protocol_identity_payload(),
        "protocol_identity_sha256": protocol_identity_sha256(),
        "grain": config.grain,
        "purpose": config.purpose,
        "learning_rate": config.learning_rate,
        "epochs": int(config.epochs),
        "sample_epochs": int(config.sample_epochs),
        "tail_start_epoch": config.tail_start_epoch,
        "tail_end_epoch": config.tail_end_epoch,
        "updates_per_epoch": UPDATES_PER_EPOCH,
        "trajectory_count": len(specs),
        "a_trajectory_count": sum(1 for s in specs if s.repeat_role == "a"),
        "b_trajectory_count": sum(1 for s in specs if s.repeat_role == "b"),
        "total_updates": len(specs) * config.epochs * UPDATES_PER_EPOCH,
        "trajectories": [spec.payload() for spec in specs],
        "sampled_trajectory_ids": list(sampled_trajectory_ids(specs)),
        "repeated_pairs": [list(pair) for pair in repeated_pair_ids(specs)],
        "formal": bool(config.purpose == "formal"),
        "frozen": {
            "epochs": FROZEN_EPOCHS,
            "sample_epochs": FROZEN_SAMPLE_EPOCHS,
            "updates_per_epoch": UPDATES_PER_EPOCH,
            "updates_per_grain": UPDATES_PER_GRAIN,
            "learning_rates": dict(GRAIN_LEARNING_RATES),
        },
    }
    probe = dict(base)
    probe.pop("plan_sha256", None)
    base["plan_sha256"] = content_sha256(probe)
    return base


def spec_by_id(
    grain: str, purpose: str, epochs: int, trajectory_id: str
) -> TrajectorySpec:
    for spec in trajectory_specs(grain, purpose=purpose, epochs=epochs):
        if spec.trajectory_id == str(trajectory_id):
            return spec
    raise T012Error(f"unknown T012 trajectory id {trajectory_id!r} for grain {grain}")


def assert_formal_plan(plan: Mapping[str, Any]) -> None:
    """Assert that a formal plan snapshot matches the frozen v2 protocol."""
    if plan.get("scientific_version") != SCIENTIFIC_VERSION:
        raise T012Error("plan is not a T012 v2 plan")
    if not plan.get("formal"):
        raise T012Error("this phase requires a formal T012 plan")
    if int(plan.get("epochs", -1)) != FROZEN_EPOCHS:
        raise T012Error("formal T012 plan must use 500 epochs")
    if int(plan.get("trajectory_count", -1)) != TRAJECTORY_COUNT:
        raise T012Error("formal T012 plan must enumerate 18 trajectories")
    if int(plan.get("a_trajectory_count", -1)) != A_TRAJECTORY_COUNT:
        raise T012Error("formal T012 plan must enumerate 15 a trajectories")
    if int(plan.get("b_trajectory_count", -1)) != B_TRAJECTORY_COUNT:
        raise T012Error("formal T012 plan must enumerate 3 b trajectories")
    if int(plan.get("total_updates", -1)) != UPDATES_PER_GRAIN:
        raise T012Error("formal T012 plan must total 9,000 updates per grain")
    if float(plan.get("learning_rate", -1.0)) != GRAIN_LEARNING_RATES[str(plan.get("grain"))]:
        raise T012Error("formal T012 plan learning rate differs from the frozen grain value")
    if int(plan.get("tail_start_epoch", -1)) != TAIL_START_EPOCH:
        raise T012Error("formal T012 plan tail must be 400/500")
    if int(plan.get("tail_end_epoch", -1)) != TAIL_END_EPOCH:
        raise T012Error("formal T012 plan tail must be 400/500")
