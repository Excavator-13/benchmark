"""T012 delivery-directory evidence layout and loaders."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from . import protocol as ab_protocol


def read_json(path: Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def read_json_required(path: Path, label: str) -> Any:
    path = Path(path)
    if not path.is_file():
        raise ab_protocol.T012Error(f"missing required evidence file {label}: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def runs_root(delivery: Path) -> Path:
    return Path(delivery) / "runs"


def attempt_dir(delivery: Path, trajectory_id: str, attempt: int) -> Path:
    return runs_root(delivery) / str(trajectory_id) / f"attempt-{int(attempt):02d}"


def list_attempts(delivery: Path, trajectory_id: str) -> List[int]:
    root = runs_root(delivery) / str(trajectory_id)
    if not root.is_dir():
        return []
    out: List[int] = []
    for child in root.iterdir():
        if child.is_dir() and child.name.startswith("attempt-"):
            try:
                out.append(int(child.name.split("-", 1)[1]))
            except ValueError:
                continue
    return sorted(out)


def attempt_status(delivery: Path, trajectory_id: str, attempt: int) -> Dict[str, Any]:
    return read_json(attempt_dir(delivery, trajectory_id, attempt) / ab_protocol.RUN_FILES["status"], default={}) or {}


def attempt_is_complete(
    delivery: Path, trajectory_id: str, attempt: int, *, epochs: int
) -> bool:
    status = attempt_status(delivery, trajectory_id, attempt)
    return (
        status.get("state") == "completed"
        and int(status.get("completed_epoch", 0)) == int(epochs)
        and int(status.get("updates", -1)) == int(epochs) * ab_protocol.UPDATES_PER_EPOCH
    )


def find_completed_attempt(
    delivery: Path, trajectory_id: str, *, epochs: int
) -> Optional[int]:
    """Select the earliest attempt that is complete (independent of any score)."""
    for attempt in list_attempts(delivery, trajectory_id):
        if attempt_is_complete(delivery, trajectory_id, attempt, epochs=epochs):
            return attempt
    return None


def load_attempt(delivery: Path, trajectory_id: str, attempt: int) -> Dict[str, Any]:
    root = attempt_dir(delivery, trajectory_id, attempt)
    if not root.is_dir():
        raise ab_protocol.T012Error(
            f"trajectory {trajectory_id!r} attempt {attempt} does not exist at {root}"
        )
    files = ab_protocol.RUN_FILES
    data = {
        "trajectory_id": str(trajectory_id),
        "attempt": int(attempt),
        "run_dir": str(root),
        "root": root,
        "status": read_json(root / files["status"], default={}) or {},
        "matrix": read_json(root / files["matrix"], default={}) or {},
        "identity": read_json(root / files["identity"], default={}) or {},
        "config": read_json(root / files["config"], default={}) or {},
        "history_doc": read_json(root / files["history"], default={}) or {},
        "scores": read_json(root / files["scores"], default={}) or {},
        "metrics": read_json(root / files["metrics"], default={}) or {},
        "baselines": read_json(root / files["baselines"], default={}) or {},
        "preprocessing": read_json(root / files["preprocessing"], default={}) or {},
        "fit_diagnostics": read_json(root / files["fit_diagnostics"], default={}) or {},
        "gradients_doc": read_json(root / files["gradients"], default={}) or {},
        "init_digest_doc": read_json(root / files["init_digest"], default={}) or {},
        "provenance": read_json(root / files["provenance"], default={}) or {},
        "billing": read_json(root / files["billing"], default={}) or {},
        "timing": read_json(root / files["timing"], default={}) or {},
    }
    data["history"] = list(data["history_doc"].get("epochs") or [])
    data["updates"] = list(data["gradients_doc"].get("updates") or [])
    return data


def evidence_view(data: Mapping[str, Any]) -> Dict[str, Any]:
    """Build the small T008-gate-compatible view used by the shared diagnostics."""
    root = Path(data["run_dir"])
    metrics = data.get("metrics") or {}
    return {
        "run_id": data["trajectory_id"],
        "run_dir": str(root),
        "state": (data.get("status") or {}).get("state"),
        "history": dict(data.get("history_doc") or {"epochs": list(data.get("history") or [])}),
        "scores": data.get("scores") or {},
        "metrics": metrics,
        "validation_metrics": metrics.get("validation") or {},
        "baselines": data.get("baselines") or {},
        "config": data.get("config") or {},
        "identity": data.get("identity") or {},
        "matrix": data.get("matrix") or {},
        "provenance": data.get("provenance") or {},
        "status": data.get("status") or {},
    }


def training_environments(delivery: Path, selected: Mapping[str, Any]) -> Dict[str, List[str]]:
    """Resolve environments for rounds that contributed to each selected attempt."""
    path = delivery / ab_protocol.ENV_SEGMENTS_FILE
    segments = {row["segment_id"]: row for row in (
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    )}
    result = {}
    fields = ("device_actual", "hostname", "platform", "kernel", "machine",
              "gpu_model", "gpu_ordinal", "gpu_capability", "driver_version",
              "runtime_version", "torch_version", "packages")
    for trajectory_id, entry in selected.items():
        data = load_attempt(delivery, trajectory_id, int(entry["attempt"]))
        end = int(data["status"]["completed_epoch"])
        environments = []
        contributed_epochs = set()
        for epoch, row in data["timing"].get("full_rounds", {}).items():
            if int(epoch) > end:
                continue
            segment = segments[row["segment_id"]]
            if segment.get("trajectory_id") != trajectory_id or segment.get("attempt") != data["attempt"]:
                raise ab_protocol.T012Error(f"{trajectory_id}: environment segment belongs to another attempt")
            environments.append(segment)
            contributed_epochs.add(int(epoch))
        if contributed_epochs != set(range(1, end + 1)):
            environments.append(data["provenance"]["environment"])
        result[trajectory_id] = sorted({
            json.dumps({field: env.get(field, "unknown") for field in fields}, sort_keys=True)
            for env in environments
        })
    return result
