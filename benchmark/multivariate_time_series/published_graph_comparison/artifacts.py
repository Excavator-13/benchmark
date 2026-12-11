"""Run-directory layout and atomic evidence persistence for T007.

Every artifact is written through a temporary sibling and an atomic replace, so
an interrupted stage never leaves a half-written report or checkpoint.  The
layout keeps each trajectory's validation evidence separate from the frozen
admission and report so a later stage can be checked, or recomputed, from saved
bytes alone.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

from . import protocol

__all__ = [
    "RunPaths",
    "prepare_run",
    "atomic_write_bytes",
    "atomic_write_json",
    "atomic_write_npz",
    "read_json",
    "read_predictions",
    "save_fit",
    "save_predictions",
    "save_admission",
    "save_report",
    "save_checkpoint_copy",
    "sha256_file",
    "manifest",
]

RUN_FILES: Mapping[str, str] = {
    "run": "run.json",
    "ledger": "ledger.json",
    "manifest": "manifest.json",
    "preflight": "preflight.json",
    "admission": "validation/admission.json",
    "records": "validation/records.json",
    "report": "report/report.json",
    "report_predictions": "report/predictions.npz",
    "report_evidence": "report/evidence.npz",
    "recompute": "recompute.json",
}


class RunPaths:
    """Concrete paths inside one T007 run directory."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def file(self, key: str) -> Path:
        return self.root / RUN_FILES[key]

    def fit_dir(self, slug: str) -> Path:
        return self.root / "fits" / slug

    def fit_summary(self, slug: str) -> Path:
        return self.fit_dir(slug) / "summary.json"

    def fit_checkpoint(self, slug: str) -> Path:
        return self.fit_dir(slug) / "last.pt"

    def fit_validation(self, slug: str) -> Path:
        return self.fit_dir(slug) / "validation-prediction.npy"

    def fit_targets(self, slug: str) -> Path:
        return self.fit_dir(slug) / "validation-targets.npy"

    def sample(self, slug: str) -> Path:
        return self.root / "cost" / f"sample-{slug}.json"

    def decision(self, dataset: str) -> Path:
        return self.root / "cost" / f"decision-{dataset}.json"

    def graph(self, dataset: str) -> Path:
        return self.root / "graph" / f"{dataset}.json"


def prepare_run(root: Path, identity: Mapping[str, Any]) -> RunPaths:
    paths = RunPaths(root)
    for directory in (
        paths.root,
        paths.root / "fits",
        paths.root / "cost",
        paths.root / "graph",
        paths.root / "validation",
        paths.root / "report",
    ):
        directory.mkdir(parents=True, exist_ok=True)
    run_path = paths.file("run")
    if run_path.is_file():
        existing = read_json(run_path)
        if existing.get("run_id") != identity.get("run_id"):
            raise protocol.ProtocolError(
                "the run directory already belongs to a different T007 run"
            )
    else:
        atomic_write_json(run_path, dict(identity))
    return paths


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
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass


def read_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise protocol.ProtocolError(f"cannot read JSON artifact {path}: {exc}") from exc


def sha256_file(path: Path) -> str:
    return protocol.sha256_file(Path(path))


def save_checkpoint_copy(source: Path, target: Path) -> None:
    data = Path(source).read_bytes()
    atomic_write_bytes(Path(target), data)


def save_fit(
    paths: RunPaths,
    *,
    slug: str,
    summary: Mapping[str, Any],
    validation_prediction: np.ndarray,
    validation_targets: np.ndarray,
    checkpoint: Optional[Path],
) -> Dict[str, str]:
    directory = paths.fit_dir(slug)
    directory.mkdir(parents=True, exist_ok=True)
    atomic_write_json(paths.fit_summary(slug), summary)
    atomic_write_npz(
        paths.fit_validation(slug).with_suffix(".npz"),
        {"prediction": validation_prediction, "targets": validation_targets},
    )
    if checkpoint is not None and Path(checkpoint).is_file():
        save_checkpoint_copy(Path(checkpoint), paths.fit_checkpoint(slug))
    return {
        "summary": sha256_file(paths.fit_summary(slug)),
        "validation": sha256_file(paths.fit_validation(slug).with_suffix(".npz")),
    }


def save_predictions(
    paths: RunPaths,
    predictions: Mapping[str, np.ndarray],
    *,
    labels: np.ndarray,
    keys: np.ndarray,
    coverage: np.ndarray,
    masks: Mapping[str, np.ndarray],
) -> Dict[str, str]:
    atomic_write_npz(paths.file("report_predictions"), predictions)
    atomic_write_npz(
        paths.file("report_evidence"),
        {
            "labels": np.asarray(labels),
            "keys": np.asarray(keys),
            "coverage": np.asarray(coverage, dtype=np.bool_),
            **{f"mask_{name}": np.asarray(mask) for name, mask in masks.items()},
        },
    )
    return {
        "predictions": sha256_file(paths.file("report_predictions")),
        "evidence": sha256_file(paths.file("report_evidence")),
    }


def read_predictions(path: Path) -> Dict[str, np.ndarray]:
    target = Path(path)
    if not target.is_file():
        raise protocol.ProtocolError(f"saved predictions do not exist: {target}")
    try:
        with np.load(target, allow_pickle=False) as bundle:
            return {key: np.asarray(bundle[key]) for key in bundle.files}
    except (OSError, ValueError) as exc:
        raise protocol.ProtocolError(f"cannot read saved predictions {target}: {exc}") from exc


def save_admission(paths: RunPaths, admission: Mapping[str, Any]) -> None:
    atomic_write_json(paths.file("admission"), admission)


def save_report(
    paths: RunPaths,
    report: Mapping[str, Any],
    predictions: Mapping[str, np.ndarray],
    *,
    labels: np.ndarray,
    keys: np.ndarray,
    coverage: np.ndarray,
    masks: Mapping[str, np.ndarray],
) -> Dict[str, str]:
    hashes = save_predictions(
        paths, predictions, labels=labels, keys=keys, coverage=coverage, masks=masks
    )
    atomic_write_json(paths.file("report"), report)
    hashes["report"] = sha256_file(paths.file("report"))
    return hashes


def manifest(paths: RunPaths) -> Dict[str, Any]:
    entries = {}
    for path in sorted(paths.root.rglob("*")):
        if path.is_file() and path.name != RUN_FILES["manifest"]:
            entries[str(path.relative_to(paths.root))] = sha256_file(path)
    payload = {
        "kind": "t007-manifest",
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "files": entries,
    }
    payload["manifest_id"] = protocol.content_sha256(payload)
    atomic_write_json(paths.file("manifest"), payload)
    return payload
