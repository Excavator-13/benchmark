"""T012 cumulative accounting ledger, limit history and pause records."""

from __future__ import annotations

import json
import math
import os
import uuid
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from .. import artifacts as t008_artifacts
from . import protocol as ab_protocol


def _read_json(path: Path, default: Any = None) -> Any:
    if not Path(path).is_file():
        return default
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    t008_artifacts.write_json_atomic(Path(path), payload)


class SessionLedger:
    """Append-only T012 cumulative ledger persisted under the grain delivery root."""

    VERSION = 1

    def __init__(self, path: Path, grain: str, *, ledger_id: Optional[str] = None, entries: Optional[List[dict]] = None):
        self.path = Path(path)
        self.grain = grain
        self.ledger_id = ledger_id or uuid.uuid4().hex
        self.entries: List[Dict[str, Any]] = list(entries or [])

    @classmethod
    def load_or_create(cls, config: ab_protocol.AblationConfig, *, require_existing: bool = False) -> "SessionLedger":
        path = config.ledger_path
        doc = _read_json(path)
        if doc is None:
            if require_existing:
                raise ab_protocol.T012Error(f"missing inherited ledger: {path}")
            ledger = cls(path, config.grain)
            ledger.write()
            return ledger
        if doc.get("scientific_version") != ab_protocol.SCIENTIFIC_VERSION:
            raise ab_protocol.T012Error(
                f"{path}: ledger is not a T012 v2 ledger "
                f"(scientific_version={doc.get('scientific_version')!r})"
            )
        if doc.get("grain") != config.grain:
            raise ab_protocol.T012Error(
                f"{path}: ledger grain {doc.get('grain')!r} != configured grain {config.grain!r}"
            )
        if not doc.get("ledger_id") or not isinstance(doc.get("entries"), list):
            raise ab_protocol.T012Error(f"{path}: invalid ledger identity or entries")
        return cls(
            path,
            config.grain,
            ledger_id=str(doc["ledger_id"]),
            entries=list(doc.get("entries") or []),
        )

    def verify_checkpoint_link(self, link: Mapping[str, Any]) -> None:
        count = int(link.get("entries_count", -1))
        if link.get("ledger_id") != self.ledger_id or not 0 <= count <= len(self.entries):
            raise ab_protocol.T012Error("inherited ledger identity or entry count differs from checkpoint")
        prefix = self.entries[:count]
        if link.get("entries_sha256") and link["entries_sha256"] != ab_protocol.content_sha256(prefix):
            raise ab_protocol.T012Error("inherited ledger entries differ from checkpoint")
        charged = sum(float(e["seconds"]) for e in prefix if e["kind"] in {"measured", "replayed", "debit"})
        if charged != float(link.get("charged_before_segment_seconds", -1)):
            raise ab_protocol.T012Error("inherited ledger charge differs from checkpoint")
        execution_id = link.get("execution_id")
        if execution_id is not None:
            segment = self.entries[count] if count < len(self.entries) else {}
            if (segment.get("execution_id") != execution_id or
                    float(segment.get("seconds", -1)) < float(link["segment_seconds_at_checkpoint"])):
                raise ab_protocol.T012Error("inherited ledger is missing the checkpoint's execution charge")

    def to_payload(self) -> Dict[str, Any]:
        return {
            "version": type(self).VERSION,
            "scientific_version": ab_protocol.SCIENTIFIC_VERSION,
            "grain": self.grain,
            "ledger_id": self.ledger_id,
            "entries": list(self.entries),
            "updated": ab_protocol.utc_now(),
        }

    def write(self) -> None:
        _write_json(self.path, self.to_payload())

    def record(
        self,
        *,
        execution_id: str,
        trajectory_id: Optional[str],
        attempt: Optional[int],
        kind: str,
        status: str,
        seconds: float,
        device: str,
        stage: str,
        note: str = "",
    ) -> Dict[str, Any]:
        if kind not in {"measured", "replayed", "estimated", "debit"}:
            raise ab_protocol.T012Error(f"unsupported ledger kind {kind!r}")
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
            raise ab_protocol.T012Error("ledger seconds must be numeric")
        seconds = float(seconds)
        if not math.isfinite(seconds) or seconds < 0:
            raise ab_protocol.T012Error("ledger seconds must be finite and >= 0")
        for existing in self.entries:
            if existing.get("execution_id") == execution_id:
                if existing.get("status") == "running":
                    existing.update({"status": status, "seconds": max(seconds, float(existing.get("seconds", 0.0))), "note": note})
                    self.write()
                    return existing
                raise ab_protocol.T012Error(f"duplicate ledger execution_id {execution_id!r}")
        entry = {
            "execution_id": execution_id,
            "trajectory_id": trajectory_id,
            "attempt": attempt,
            "kind": kind,
            "status": status,
            "seconds": seconds,
            "device": device,
            "stage": stage,
            "note": note,
            "recorded": ab_protocol.utc_now(),
        }
        self.entries.append(entry)
        self.write()
        return entry

    def measured_seconds(self, *, trajectory_id: Optional[str] = None, attempt: Optional[int] = None, stage: Optional[str] = None) -> float:
        total = 0.0
        for entry in self.entries:
            if entry.get("kind") not in {"measured", "replayed"}:
                continue
            if trajectory_id is not None and entry.get("trajectory_id") != trajectory_id:
                continue
            if attempt is not None and entry.get("attempt") != attempt:
                continue
            if stage is not None and entry.get("stage") != stage:
                continue
            total += float(entry.get("seconds", 0.0))
        return float(total)

    def total_charged_seconds(self) -> float:
        return float(
            sum(
                float(e.get("seconds", 0.0))
                for e in self.entries
                if e.get("kind") in {"measured", "replayed", "debit"}
            )
        )

    def attempts_for(self, trajectory_id: str) -> Dict[int, Dict[str, Any]]:
        out: Dict[int, Dict[str, Any]] = {}
        for entry in self.entries:
            if entry.get("trajectory_id") != trajectory_id:
                continue
            attempt = int(entry.get("attempt") or 0)
            row = out.setdefault(attempt, {"attempt": attempt, "seconds": 0.0, "statuses": []})
            if entry.get("kind") in {"measured", "replayed"}:
                row["seconds"] += float(entry.get("seconds", 0.0))
            row["statuses"].append(entry.get("status"))
        return out

    def summary(self) -> Dict[str, Any]:
        return {
            "ledger_id": self.ledger_id,
            "grain": self.grain,
            "entry_count": len(self.entries),
            "total_charged_seconds": self.total_charged_seconds(),
            "entries": list(self.entries),
        }


def record_limit_history(config: ab_protocol.AblationConfig, *, reason: str = "config snapshot") -> Dict[str, Any]:
    """Append the configured limits when they differ from the latest recorded snapshot."""
    path = config.limits_history_path
    history = _read_json(path, default=None)
    if history is None:
        history = {"history": []}
    entries = list(history.get("history") or [])
    current = config.limits.payload(device=config.device) if False else config.limits.payload()
    previous = entries[-1].get("limits") if entries else None
    if previous != current:
        entries.append(
            {
                "recorded": ab_protocol.utc_now(),
                "reason": reason,
                "device": config.device,
                "limits": current,
                "previous_limits": previous,
                "config_sha256": ab_protocol.content_sha256(config.science_snapshot()),
            }
        )
        history["history"] = entries
        _write_json(path, history)
    return {"history": entries}


def load_limit_history(config: ab_protocol.AblationConfig) -> Dict[str, Any]:
    return _read_json(config.limits_history_path, default={"history": []})


def record_pause(delivery_dir: Path, stage: str, reason: str, detail: Optional[Mapping[str, Any]] = None) -> Path:
    """Write a machine-readable pause record; the newest one is always ``pauses/latest.json``."""
    root = Path(delivery_dir) / ab_protocol.PAUSES_DIR
    root.mkdir(parents=True, exist_ok=True)
    payload = {
        "scientific_version": ab_protocol.SCIENTIFIC_VERSION,
        "stage": str(stage),
        "reason": str(reason),
        "detail": dict(detail or {}),
        "recorded": ab_protocol.utc_now(),
    }
    stamp = payload["recorded"].replace(":", "-")
    path = root / f"{stage}-{stamp}.json"
    _write_json(path, payload)
    _write_json(root / "latest.json", payload)
    return path


def clear_pause(delivery_dir: Path) -> None:
    latest = Path(delivery_dir) / ab_protocol.PAUSES_DIR / "latest.json"
    if latest.is_file():
        latest.unlink()
