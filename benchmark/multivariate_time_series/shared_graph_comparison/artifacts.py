"""T010-local run/attempt layout, ledger, atomic writes and manifests.

Nothing in this module writes outside a resolved T010 destination.  A fixture
run defaults to ``scratch/t010-shared-graph/<run-id>``; a formal run must be a
fresh top-level ``research/runs/p02-t010-shared-graph-<run-id>`` directory.
Other task directories, symlink destinations, path traversal and overwriting an
existing incompatible run are rejected.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
import re
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import protocol

__all__ = [
    "PURPOSES",
    "FIXTURE_ROOT_REL",
    "FORMAL_ROOT_REL",
    "FORMAL_RUN_PREFIX",
    "RUN_KIND",
    "ATTEMPT_KIND",
    "LEDGER_KIND",
    "MANIFEST_KIND",
    "RunPathError",
    "RunPaths",
    "AttemptPaths",
    "RunDirectory",
    "Ledger",
    "now",
    "validate_run_id",
    "resolve_run_dir",
    "create_run",
    "open_run",
    "open_or_create_run",
    "create_attempt",
    "open_attempt",
    "at_least",
    "atomic_write_bytes",
    "atomic_write_json",
    "atomic_write_npz",
    "read_json",
    "write_manifest",
    "verify_manifest",
    "sha256_file",
]

PURPOSES: Tuple[str, ...] = ("fixture", "formal")
FIXTURE_ROOT_REL = Path("scratch") / "t010-shared-graph"
FORMAL_ROOT_REL = Path("research") / "runs"
FORMAL_RUN_PREFIX = "p02-t010-shared-graph-"
RUN_KIND = "t010-run"
ATTEMPT_KIND = "t010-attempt"
LEDGER_KIND = "t010-ledger"
MANIFEST_KIND = "t010-manifest"
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_ATTEMPT_RE = re.compile(r"^attempt-(\d+)$")


class RunPathError(protocol.ProtocolError):
    """Raised when a T010 destination violates the isolation contract."""


def now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    return protocol.sha256_file(Path(path))


# ---------------------------------------------------------------------------
# destination resolution and symlink checks
# ---------------------------------------------------------------------------


def _repo_root(repo_root: Optional[Path]) -> Path:
    return (Path(repo_root) if repo_root is not None else protocol.REPO_ROOT).resolve()


def validate_run_id(run_id: Any) -> str:
    if not isinstance(run_id, str) or not _RUN_ID_RE.fullmatch(run_id):
        raise RunPathError(
            "run_id must be a safe single path component matching "
            "[A-Za-z0-9][A-Za-z0-9._-]{0,127}"
        )
    if run_id in {".", ".."} or ".." in run_id or "/" in run_id or "\\" in run_id:
        raise RunPathError(f"run_id contains a path separator or traversal: {run_id!r}")
    return run_id


def _lexical_absolute(path: Path, repo_root: Path) -> Path:
    value = Path(path).expanduser()
    if not value.is_absolute():
        value = repo_root / value
    # abspath collapses '.' but deliberately retains '..' for the explicit check.
    absolute = Path(os.path.abspath(str(value)))
    if ".." in Path(str(Path(path).expanduser())).parts:
        raise RunPathError(f"path traversal is not accepted: {path}")
    return absolute


def _check_no_symlink_components(path: Path, repo_root: Path) -> None:
    """Reject symlinks below the repository or temp root, including the target."""
    if path.is_symlink():
        raise RunPathError(f"symlink destinations are not accepted: {path}")
    temp_root = Path(tempfile.gettempdir()).resolve()
    current = path
    while current != current.parent:
        # The OS may expose /var and /tmp as symlinks.  Stop at the resolved
        # temp root; it is the first trusted boundary.
        try:
            if current.resolve() == temp_root:
                break
        except OSError:
            pass
        if current == repo_root:
            break
        if current.is_symlink():
            raise RunPathError(f"symlink path component is not accepted: {current}")
        current = current.parent


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def resolve_helper_output(path: Path, *, repo_root: Optional[Path] = None) -> Path:
    """Standalone receipts and caches must use a fresh T010 destination."""
    root = _repo_root(repo_root)
    candidate = _lexical_absolute(path, root)
    _check_no_symlink_components(candidate, root)
    resolved = candidate.resolve()
    fixture_root = root / FIXTURE_ROOT_REL
    temp_root = Path(tempfile.gettempdir()).resolve()
    in_fixture = resolved != fixture_root and resolved.is_relative_to(fixture_root)
    in_temp = resolved.is_relative_to(temp_root) and any(
        part.startswith("t010-") for part in resolved.relative_to(temp_root).parts[:-1]
    )
    if not (in_fixture or in_temp):
        raise RunPathError("helper output must be under scratch/t010-shared-graph or a T010 temporary directory")
    if resolved.exists():
        raise RunPathError(f"refusing to overwrite helper output: {resolved}")
    for parent in resolved.parents:
        if (parent / "run.json").exists():
            raise RunPathError("helper output must be external to existing run evidence")
    return resolved


def resolve_run_dir(
    purpose: str,
    run_id: str,
    *,
    run_dir: Optional[Path] = None,
    repo_root: Optional[Path] = None,
) -> Path:
    """Resolve and validate the only allowed T010 destination for this run."""
    if purpose not in PURPOSES:
        raise RunPathError(f"purpose must be one of {list(PURPOSES)}, got {purpose!r}")
    validate_run_id(run_id)
    root = _repo_root(repo_root)
    if purpose == "formal":
        if not run_id.startswith(FORMAL_RUN_PREFIX) or len(run_id) == len(FORMAL_RUN_PREFIX):
            raise RunPathError(
                "formal T010 runs must have run_id "
                f"'{FORMAL_RUN_PREFIX}<run-id>'"
            )
    formal_root = (root / FORMAL_ROOT_REL).resolve()
    fixture_root = (root / FIXTURE_ROOT_REL).resolve()
    if run_dir is None:
        if purpose == "formal":
            candidate = root / FORMAL_ROOT_REL / run_id
        else:
            candidate = root / FIXTURE_ROOT_REL / run_id
    else:
        candidate = _lexical_absolute(Path(run_dir), root)
        if candidate.name != run_id:
            raise RunPathError(
                f"run directory name {candidate.name!r} differs from run_id {run_id!r}"
            )
    _check_no_symlink_components(candidate, root)
    resolved = candidate.resolve(strict=False)
    if purpose == "formal":
        if resolved.parent != formal_root or resolved.name != run_id:
            raise RunPathError(
                "formal T010 run must be a direct child of research/runs with "
                f"run_id {run_id!r}: {resolved}"
            )
        if not resolved.name.startswith(FORMAL_RUN_PREFIX):
            raise RunPathError(
                f"formal T010 run directory must start with {FORMAL_RUN_PREFIX}: {resolved.name}"
            )
    else:
        if _is_relative_to(resolved, formal_root):
            raise RunPathError(
                "fixture output may not enter research/runs or another task directory"
            )
        for forbidden in ("dataset", "benchmark", "research", "openspec", ".git"):
            if _is_relative_to(resolved, (root / forbidden).resolve()):
                raise RunPathError(
                    f"fixture output may not enter repository input area {forbidden!r}"
                )
        temp_root = Path(tempfile.gettempdir()).resolve()
        if not _is_relative_to(resolved, fixture_root) and not _is_relative_to(
            resolved, temp_root
        ):
            raise RunPathError(
                "fixture output must be under scratch/t010-shared-graph/ or a "
                f"verified temporary directory: {resolved}"
            )
    return resolved


# ---------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunPaths:
    root: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", Path(self.root))

    @property
    def run_json(self) -> Path:
        return self.root / "run.json"

    @property
    def ledger_json(self) -> Path:
        return self.root / "ledger.json"

    @property
    def manifest_json(self) -> Path:
        return self.root / "manifest.json"

    @property
    def preflight_json(self) -> Path:
        return self.root / "preflight.json"

    @property
    def pause_json(self) -> Path:
        return self.root / "pause.json"

    @property
    def inputs_dir(self) -> Path:
        return self.root / "inputs"

    @property
    def graph_dir(self) -> Path:
        return self.root / "graph"

    @property
    def fits_dir(self) -> Path:
        return self.root / "fits"

    @property
    def cost_dir(self) -> Path:
        return self.root / "cost"

    @property
    def validation_dir(self) -> Path:
        return self.root / "validation"

    @property
    def report_dir(self) -> Path:
        return self.root / "report"

    def fit_dir(self, slug: str) -> Path:
        _validate_slug(slug)
        return self.fits_dir / slug

    def attempt_dir(self, slug: str, attempt_id: str) -> Path:
        _validate_slug(slug)
        validate_attempt_id(attempt_id)
        return self.fit_dir(slug) / attempt_id


@dataclass(frozen=True)
class AttemptPaths:
    root: Path
    run_root: Path
    slug: str
    attempt_id: str
    condition_id: str

    @property
    def attempt_json(self) -> Path:
        return self.root / "attempt.json"

    @property
    def manifest_json(self) -> Path:
        return self.root / "manifest.json"

    @property
    def checkpoint(self) -> Path:
        return self.root / "last.pt"

    @property
    def best_checkpoint(self) -> Path:
        return self.root / "best.pt"

    @property
    def validation_prediction(self) -> Path:
        return self.root / "validation-prediction.npz"


def _validate_slug(slug: Any) -> str:
    if not isinstance(slug, str) or not _SAFE_NAME_RE.fullmatch(slug):
        raise RunPathError(f"unsafe T010 condition slug: {slug!r}")
    return slug


def validate_attempt_id(attempt_id: Any) -> str:
    if not isinstance(attempt_id, str) or not _SAFE_NAME_RE.fullmatch(attempt_id):
        raise RunPathError(f"unsafe T010 attempt id: {attempt_id!r}")
    if attempt_id in {".", ".."} or ".." in attempt_id:
        raise RunPathError(f"unsafe T010 attempt id: {attempt_id!r}")
    return attempt_id


# ---------------------------------------------------------------------------
# atomic persistence
# ---------------------------------------------------------------------------


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(temporary, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    atomic_write_bytes(
        Path(path),
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8"),
    )


def atomic_write_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(temporary, "wb") as handle:
            np.savez(handle, **{key: np.asarray(value) for key, value in arrays.items()})
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass


def read_json(path: Path) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError) as exc:
        raise protocol.ProtocolError(f"cannot read JSON artifact {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise protocol.ProtocolError(f"JSON artifact is not an object: {path}")
    return payload


# ---------------------------------------------------------------------------
# run identity / lifecycle
# ---------------------------------------------------------------------------


def _build_run_identity(
    *,
    purpose: str,
    run_id: str,
    command: Optional[Mapping[str, Any]],
    config: Optional[Mapping[str, Any]],
    repo_root: Path,
) -> Dict[str, Any]:
    if purpose == "formal":
        if config is None:
            formal_config = protocol.FormalConfig().as_dict()
        else:
            formal_config = protocol.FormalConfig.from_mapping(dict(config)).as_dict()
    else:
        formal_config = {
            "purpose": "fixture",
            "dataset": protocol.DATASET,
            "mode": protocol.MODE,
            "model": protocol.MODEL,
            "epochs": "explicit-short-fixture-budget",
            "formal_claim": False,
        }
        if config is not None:
            formal_config.update(dict(config))
    source = {
        "scope": "task-local T010 implementation and tests; no other task source",
        "files": protocol.package_inventory(repo_root, include_tests=True),
        "runtime_files": protocol.package_inventory(repo_root, include_tests=False),
        "dependencies": protocol.dependency_inventory(repo_root),
    }
    source["inventory_id"] = protocol.content_sha256(source)
    payload: Dict[str, Any] = {
        "kind": RUN_KIND,
        "artifact_format_version": protocol.ARTIFACT_FORMAT_VERSION,
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "task_id": protocol.TASK_ID,
        "change": protocol.CHANGE_NAME,
        "purpose": purpose,
        "run_id": run_id,
        "protocol": protocol.protocol_identity_payload(),
        "protocol_id": protocol.protocol_content_sha256(),
        "source": source,
        "config": formal_config,
        "command": dict(command or {}),
        "created_at": now(),
    }
    payload["identity_id"] = run_identity_id(payload)
    return payload


def run_identity_id(identity: Mapping[str, Any]) -> str:
    core = {
        key: value
        for key, value in identity.items()
        if key not in {"created_at", "identity_id"}
    }
    return protocol.content_sha256(core)


def _verify_run_identity(identity: Mapping[str, Any], root: Path) -> None:
    if identity.get("kind") != RUN_KIND:
        raise RunPathError(
            f"{root} does not belong to a T010 run (kind={identity.get('kind')!r})"
        )
    if identity.get("scientific_version") != protocol.SCIENTIFIC_VERSION:
        raise RunPathError("run identity has a different scientific version")
    if identity.get("task_id") != protocol.TASK_ID or identity.get("change") != protocol.CHANGE_NAME:
        raise RunPathError("run identity belongs to another task or change")
    if identity.get("purpose") not in PURPOSES:
        raise RunPathError("run identity has an unsupported purpose")
    if identity.get("identity_id") != run_identity_id(identity):
        raise RunPathError("run identity digest does not match its frozen fields")
    if identity.get("protocol") != protocol.protocol_identity_payload():
        raise RunPathError("run protocol documents differ from the frozen T010 protocol")


def _run_directories(paths: RunPaths) -> Tuple[Path, ...]:
    return (
        paths.inputs_dir,
        paths.graph_dir,
        paths.fits_dir,
        paths.cost_dir,
        paths.validation_dir,
        paths.report_dir,
    )


@dataclass
class RunDirectory:
    root: Path
    paths: RunPaths
    identity: Dict[str, Any]

    @property
    def purpose(self) -> str:
        return str(self.identity["purpose"])

    @property
    def run_id(self) -> str:
        return str(self.identity["run_id"])

    def ledger(self) -> "Ledger":
        return Ledger.load(self.root, run_identity=self.identity)

    def attempts(self, slug: str) -> List[AttemptPaths]:
        base = self.paths.fit_dir(slug)
        if not base.is_dir():
            return []
        attempts: List[AttemptPaths] = []
        for path in sorted(base.iterdir(), key=lambda item: item.name):
            if path.is_dir() and _ATTEMPT_RE.fullmatch(path.name) and (path / "attempt.json").is_file():
                attempts.append(open_attempt(path))
        return attempts

    def latest_attempt(self, slug: str) -> Optional[AttemptPaths]:
        attempts = self.attempts(slug)
        if not attempts:
            return None

        def number(item: AttemptPaths) -> int:
            match = _ATTEMPT_RE.fullmatch(item.attempt_id)
            return int(match.group(1)) if match else -1

        return max(attempts, key=number)

    def new_attempt(self, condition: protocol.Condition, *, attempt_id: Optional[str] = None) -> AttemptPaths:
        condition.validate()
        return create_attempt(self, condition, attempt_id=attempt_id)


def _initialise_ledger(run: RunDirectory) -> None:
    if run.paths.ledger_json.exists():
        return
    atomic_write_json(
        run.paths.ledger_json,
        {
            "kind": LEDGER_KIND,
            "artifact_format_version": protocol.ARTIFACT_FORMAT_VERSION,
            "scientific_version": protocol.SCIENTIFIC_VERSION,
            "run_id": run.run_id,
            "purpose": run.purpose,
            "limit_seconds": protocol.CUMULATIVE_SECONDS,
            "entries": [],
            "total_seconds": 0.0,
            "created_at": now(),
        },
    )


def open_run(run_dir: Path, *, repo_root: Optional[Path] = None) -> RunDirectory:
    root = Path(run_dir)
    if root.is_symlink():
        raise RunPathError(f"symlink run directory is not accepted: {root}")
    root = root.resolve()
    root_meta = _repo_root(repo_root)
    _check_no_symlink_components(root, root_meta)
    identity = read_json(root / "run.json")
    _verify_run_identity(identity, root)
    if identity.get("run_id") != root.name:
        raise RunPathError(
            f"run.json run_id {identity.get('run_id')!r} differs from directory {root.name!r}"
        )
    resolved = resolve_run_dir(str(identity["purpose"]), str(identity["run_id"]), run_dir=root, repo_root=root_meta)
    if resolved != root:
        raise RunPathError("run directory does not resolve to its recorded destination")
    paths = RunPaths(root)
    for directory in _run_directories(paths):
        if not directory.is_dir() or directory.is_symlink():
            raise RunPathError(f"required T010 run directory is missing or is a symlink: {directory}")
    ledger = Ledger.load(root, run_identity=identity)
    return RunDirectory(root=root, paths=paths, identity=identity)


def create_run(
    *,
    purpose: str,
    run_id: str,
    run_dir: Optional[Path] = None,
    command: Optional[Mapping[str, Any]] = None,
    config: Optional[Mapping[str, Any]] = None,
    repo_root: Optional[Path] = None,
) -> RunDirectory:
    """Create a brand-new T010 run; an existing run identity is never overwritten."""
    root = _repo_root(repo_root)
    destination = resolve_run_dir(purpose, run_id, run_dir=run_dir, repo_root=root)
    if destination.exists() or destination.is_symlink():
        raise RunPathError(
            f"refusing to overwrite an existing destination: {destination}; "
            "use open_run or open_or_create_run for a compatible T010 run"
        )
    destination.mkdir(parents=True, exist_ok=False)
    paths = RunPaths(destination)
    for directory in _run_directories(paths):
        directory.mkdir(parents=True, exist_ok=True)
    identity = _build_run_identity(
        purpose=purpose,
        run_id=run_id,
        command=command,
        config=config,
        repo_root=root,
    )
    # The destination is fresh, so exclusive creation is a second guard against
    # an unexpected concurrent writer.
    try:
        with open(paths.run_json, "x", encoding="utf-8") as handle:
            json.dump(identity, handle, ensure_ascii=False, indent=2, sort_keys=True)
    except FileExistsError as exc:
        raise RunPathError(f"run identity appeared concurrently: {paths.run_json}") from exc
    run = RunDirectory(root=destination, paths=paths, identity=identity)
    _initialise_ledger(run)
    return run


def open_or_create_run(
    *,
    purpose: str,
    run_id: str,
    run_dir: Optional[Path] = None,
    command: Optional[Mapping[str, Any]] = None,
    config: Optional[Mapping[str, Any]] = None,
    repo_root: Optional[Path] = None,
) -> RunDirectory:
    """Open an existing (possibly resumed) run or create it on a fresh path.

    For an existing run only immutable identity fields are compared.  A fresh
    command (for example preflight followed by fit) does not alter its identity.
    """
    root = _repo_root(repo_root)
    destination = resolve_run_dir(purpose, run_id, run_dir=run_dir, repo_root=root)
    if destination.exists():
        if not (destination / "run.json").is_file():
            raise RunPathError(
                f"existing destination has no T010 run identity: {destination}"
            )
        run = open_run(destination, repo_root=root)
        if run.purpose != purpose or run.run_id != run_id:
            raise RunPathError("existing run purpose or run_id differs from the request")
        if config is not None:
            if purpose == "formal":
                expected = protocol.FormalConfig.from_mapping(dict(config)).as_dict()
            else:
                expected = dict(run.identity.get("config", {}))
                expected.update(dict(config))
            if expected != run.identity.get("config"):
                raise RunPathError("existing run configuration differs from the request")
        return run
    return create_run(
        purpose=purpose,
        run_id=run_id,
        run_dir=run_dir,
        command=command,
        config=config,
        repo_root=root,
    )


# ---------------------------------------------------------------------------
# independent attempts
# ---------------------------------------------------------------------------


def create_attempt(
    run: RunDirectory,
    condition: protocol.Condition,
    *,
    attempt_id: Optional[str] = None,
) -> AttemptPaths:
    condition.validate()
    slug = condition.slug()
    base = run.paths.fit_dir(slug)
    base.mkdir(parents=True, exist_ok=True)
    existing = []
    if base.is_dir():
        for path in base.iterdir():
            match = _ATTEMPT_RE.fullmatch(path.name)
            if path.is_dir() and match:
                existing.append(int(match.group(1)))
    if attempt_id is None:
        next_number = max(existing) + 1 if existing else 1
        attempt_id = f"attempt-{next_number:03d}"
    validate_attempt_id(attempt_id)
    root = base / attempt_id
    if root.exists() or root.is_symlink():
        raise RunPathError(f"refusing to overwrite existing attempt: {root}")
    root.mkdir(parents=False, exist_ok=False)
    identity = {
        "kind": ATTEMPT_KIND,
        "artifact_format_version": protocol.ARTIFACT_FORMAT_VERSION,
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "task_id": protocol.TASK_ID,
        "purpose": run.purpose,
        "run_id": run.run_id,
        "condition": condition.identity_payload(),
        "condition_id": condition.condition_id(),
        "condition_slug": slug,
        "attempt_id": attempt_id,
        "created_at": now(),
    }
    identity["attempt_identity_id"] = protocol.content_sha256(identity)
    try:
        with open(root / "attempt.json", "x", encoding="utf-8") as handle:
            json.dump(identity, handle, ensure_ascii=False, indent=2, sort_keys=True)
    except FileExistsError as exc:
        raise RunPathError(f"attempt identity appeared concurrently: {root}") from exc
    return AttemptPaths(
        root=root,
        run_root=run.root,
        slug=slug,
        attempt_id=attempt_id,
        condition_id=condition.condition_id(),
    )


def open_attempt(attempt_dir: Path) -> AttemptPaths:
    root = Path(attempt_dir)
    if root.is_symlink() or not root.is_dir():
        raise RunPathError(f"not a regular T010 attempt directory: {root}")
    identity = read_json(root / "attempt.json")
    if identity.get("kind") != ATTEMPT_KIND:
        raise RunPathError(f"{root} is not a T010 attempt")
    if identity.get("scientific_version") != protocol.SCIENTIFIC_VERSION:
        raise RunPathError("attempt has a different scientific version")
    if identity.get("attempt_identity_id") != protocol.content_sha256(
        {k: v for k, v in identity.items() if k != "attempt_identity_id"}
    ):
        raise RunPathError("attempt identity digest does not match its fields")
    slug = _validate_slug(identity.get("condition_slug"))
    attempt_id = validate_attempt_id(identity.get("attempt_id"))
    if root.parent.name != slug or root.name != attempt_id:
        raise RunPathError("attempt directory layout differs from its recorded identity")
    return AttemptPaths(
        root=root.resolve(),
        run_root=root.parent.parent.parent.resolve(),
        slug=slug,
        attempt_id=attempt_id,
        condition_id=str(identity.get("condition_id")),
    )


# ---------------------------------------------------------------------------
# independent ledger
# ---------------------------------------------------------------------------


class Ledger:
    """Per-run append-only active-execution ledger with idempotent charge ids.

    This first-stage implementation owns the identity and idempotency contract;
    timing observers and budget gates are added by the later T010 stages.  It
    never shares a ledger with T007 and never resets one on path changes.
    """

    def __init__(self, path: Path, payload: Dict[str, Any]):
        self.path = Path(path)
        self.payload = payload

    @property
    def entries(self) -> List[Dict[str, Any]]:
        return self.payload["entries"]

    @property
    def total_seconds(self) -> float:
        return float(self.payload["total_seconds"])

    @property
    def limit_seconds(self) -> float:
        return float(self.payload["limit_seconds"])

    @property
    def remaining_seconds(self) -> float:
        return self.limit_seconds - self.total_seconds

    @classmethod
    def load(cls, run_dir: Path, *, run_identity: Mapping[str, Any]) -> "Ledger":
        path = Path(run_dir) / "ledger.json"
        payload = read_json(path)
        if payload.get("kind") != LEDGER_KIND:
            raise RunPathError(f"{path} is not a T010 ledger")
        if payload.get("scientific_version") != protocol.SCIENTIFIC_VERSION:
            raise RunPathError("T010 ledger scientific version differs")
        if payload.get("run_id") != run_identity.get("run_id"):
            raise RunPathError("T010 ledger belongs to a different run_id")
        if payload.get("purpose") != run_identity.get("purpose"):
            raise RunPathError("T010 ledger belongs to a different purpose")
        if float(payload.get("limit_seconds", -1)) != float(protocol.CUMULATIVE_SECONDS):
            raise RunPathError("T010 ledger cumulative limit differs from the protocol")
        entries = payload.get("entries")
        if not isinstance(entries, list):
            raise RunPathError("T010 ledger entries must be a list")
        seen: Dict[str, Dict[str, Any]] = {}
        total = 0.0
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                raise RunPathError("T010 ledger entry is not an object")
            charge_id = entry.get("charge_id")
            if not isinstance(charge_id, str) or not charge_id:
                raise RunPathError("T010 ledger entry has no charge_id")
            if charge_id in seen:
                if seen[charge_id] != entry:
                    raise RunPathError(
                        f"T010 ledger repeats charge_id {charge_id!r} with different content"
                    )
                continue
            seen[charge_id] = entry
            try:
                seconds = float(entry.get("seconds"))
            except (TypeError, ValueError) as exc:
                raise RunPathError("T010 ledger entry seconds are not numeric") from exc
            if not math.isfinite(seconds) or seconds < 0:
                raise RunPathError("T010 ledger entry seconds must be finite and nonnegative")
            total += seconds
            if entry.get("sequence") != index + 1:
                raise RunPathError("T010 ledger sequence is not contiguous")
        if not math.isclose(total, float(payload.get("total_seconds", -1)), rel_tol=0.0, abs_tol=1e-9):
            raise RunPathError("T010 ledger total does not equal its entry sum")
        return cls(path, payload)

    def _save(self) -> None:
        atomic_write_json(self.path, self.payload)

    def charge(
        self,
        charge_id: str,
        seconds: float,
        *,
        kind: str,
        detail: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Append a charge once. Replaying the exact charge id is a no-op."""
        if not isinstance(charge_id, str) or not charge_id:
            raise RunPathError("charge_id must be a non-empty string")
        try:
            value = float(seconds)
        except (TypeError, ValueError) as exc:
            raise RunPathError("charged seconds must be numeric") from exc
        if not math.isfinite(value) or value < 0:
            raise RunPathError("charged seconds must be finite and nonnegative")
        if not isinstance(kind, str) or not kind:
            raise RunPathError("charge kind must be a non-empty string")
        for entry in self.entries:
            if entry.get("charge_id") == charge_id:
                if (
                    entry.get("kind") == kind
                    and math.isclose(float(entry.get("seconds", -1)), value, rel_tol=0.0, abs_tol=1e-12)
                    and dict(entry.get("detail") or {}) == dict(detail or {})
                ):
                    return dict(entry)
                raise RunPathError(
                    f"charge_id {charge_id!r} was already used with different content"
                )
        entry = {
            "sequence": len(self.entries) + 1,
            "charge_id": charge_id,
            "kind": kind,
            "seconds": value,
            "detail": dict(detail or {}),
            "created_at": now(),
        }
        self.entries.append(entry)
        self.payload["total_seconds"] = float(self.total_seconds + value)
        self._save()
        return dict(entry)


# ---------------------------------------------------------------------------
# content manifest
# ---------------------------------------------------------------------------


def _safe_relative(value: Any) -> Optional[str]:
    if not isinstance(value, str) or not value or value.startswith("/"):
        return None
    if "\\" in value or "\x00" in value or ":" in value:
        return None
    parts = Path(value).parts
    if any(part in {"", ".", ".."} for part in parts):
        return None
    return Path(*parts).as_posix()


def _iter_files(root: Path) -> List[Path]:
    files: List[Path] = []
    for current, directories, names in os.walk(root, followlinks=False):
        current_path = Path(current)
        for directory in directories:
            directory_path = current_path / directory
            if directory_path.is_symlink():
                raise RunPathError(f"symlink directory cannot enter a manifest: {directory_path}")
        for name in names:
            path = current_path / name
            if path.is_symlink():
                raise RunPathError(f"symlink file cannot enter a manifest: {path}")
            if path.is_file():
                files.append(path)
    return sorted(files)


def write_manifest(
    root: Path,
    *,
    kind: str = MANIFEST_KIND,
    exclude: Iterable[str] = (),
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Hash every actual file under ``root`` into an atomic content manifest."""
    root_path = Path(root)
    if root_path.is_symlink() or not root_path.is_dir():
        raise RunPathError(f"manifest root is not a regular directory: {root_path}")
    excluded = set(exclude) | {'active-stage.json', 'pause.json', '.worker.lock'}
    files: Dict[str, str] = {}
    for path in _iter_files(root_path):
        relative = path.relative_to(root_path).as_posix()
        if relative == "manifest.json" or relative in excluded:
            continue
        if any(relative.startswith(item.rstrip("/") + "/") for item in excluded):
            continue
        files[relative] = sha256_file(path)
    run_json_path = root_path / "run.json"
    run_id = None
    purpose = None
    if run_json_path.is_file():
        run_identity = read_json(run_json_path)
        run_id = run_identity.get("run_id")
        purpose = run_identity.get("purpose")
    payload: Dict[str, Any] = {
        "kind": kind,
        "artifact_format_version": protocol.ARTIFACT_FORMAT_VERSION,
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "run_id": run_id,
        "purpose": purpose,
        "files": files,
        "generated_at": now(),
    }
    if extra:
        payload.update(dict(extra))
    if 'ledger.json' in files:
        ledger = Ledger.load(root_path, run_identity=run_identity)
        payload['ledger_prefix'] = {'entries': len(ledger.entries), 'sha256': files['ledger.json']}
    payload["manifest_id"] = protocol.content_sha256(
        {key: value for key, value in payload.items() if key != "manifest_id"}
    )
    atomic_write_json(root_path / "manifest.json", payload)
    return payload


def verify_manifest(
    root: Path,
    *,
    manifest_path: Optional[Path] = None,
    required_prefixes: Sequence[str] = (),
    allow_extra: bool = False,
) -> Dict[str, Any]:
    """Verify current bytes against a saved manifest without following symlinks."""
    root_path = Path(root)
    path = Path(manifest_path) if manifest_path is not None else root_path / "manifest.json"
    try:
        manifest = read_json(path)
    except protocol.ProtocolError as exc:
        return {
            "status": "fail",
            "errors": [str(exc)],
            "missing": [],
            "mismatch": [],
            "extra": [],
            "unsafe": [],
            "symlinks": [],
            "manifest": str(path),
            "manifest_sha256": None,
        }
    errors: List[str] = []
    if manifest.get("kind") != MANIFEST_KIND:
        errors.append(f"manifest kind is not {MANIFEST_KIND!r}")
    body = {key: value for key, value in manifest.items() if key != "manifest_id"}
    if manifest.get("manifest_id") != protocol.content_sha256(body):
        errors.append("manifest_id does not match its payload")
    files = manifest.get("files")
    if not isinstance(files, dict):
        errors.append("manifest files must be an object")
        files = {}
    missing: List[str] = []
    mismatch: List[str] = []
    extra: List[str] = []
    unsafe: List[str] = []
    symlinks: List[str] = []
    manifest_paths = set()
    for relative, expected in files.items():
        safe = _safe_relative(relative)
        if safe is None or safe != relative:
            unsafe.append(str(relative))
            continue
        manifest_paths.add(safe)
        target = root_path / safe
        if target.is_symlink():
            symlinks.append(safe)
            continue
        try:
            resolved = target.resolve(strict=True)
        except OSError:
            missing.append(safe)
            continue
        if not _is_relative_to(resolved, root_path.resolve()) or not resolved.is_file():
            unsafe.append(safe)
            continue
        try:
            actual = sha256_file(resolved)
        except OSError:
            missing.append(safe)
            continue
        if actual != expected:
            if safe == 'ledger.json' and _matches_ledger_prefix(root_path, manifest, expected):
                continue
            mismatch.append(safe)
    try:
        actual_files = {
            item.relative_to(root_path).as_posix()
            for item in _iter_files(root_path)
            if item != path and item.relative_to(root_path).as_posix() not in {'active-stage.json', 'pause.json', '.worker.lock'}
        }
    except RunPathError as exc:
        symlinks.append(str(exc))
        actual_files = set()
    extra = sorted(actual_files - manifest_paths)
    for prefix in required_prefixes:
        if not any(name.startswith(prefix) for name in manifest_paths):
            errors.append(f"manifest has no required file under {prefix!r}")
    ok = not (errors or missing or mismatch or unsafe or symlinks) and (
        allow_extra or not extra
    )
    return {
        "status": "pass" if ok else "fail",
        "errors": errors,
        "missing": sorted(missing),
        "mismatch": sorted(mismatch),
        "extra": extra,
        "unsafe": sorted(unsafe),
        "symlinks": sorted(symlinks),
        "manifest": str(path),
        "manifest_sha256": sha256_file(path) if path.is_file() else None,
        "entries": len(files),
        "manifest_id": manifest.get("manifest_id"),
    }


def _matches_ledger_prefix(root, manifest, expected):
    """Check the exact sealed ledger prefix while allowing validated appends."""
    prefix = manifest.get('ledger_prefix')
    if not isinstance(prefix, dict) or prefix.get('sha256') != expected:
        return False
    ledger = Ledger.load(root, run_identity=read_json(root / 'run.json'))
    count = prefix.get('entries')
    if not isinstance(count, int) or not 0 <= count <= len(ledger.entries):
        return False
    entries = ledger.entries[:count]
    original = {**ledger.payload, 'entries': entries,
                'total_seconds': sum((entry['seconds'] for entry in entries), 0.0)}
    encoded = json.dumps(original, ensure_ascii=False, indent=2, sort_keys=True).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest() == expected


def at_least(value: float, threshold: float) -> bool:
    return float(value) >= float(threshold)
