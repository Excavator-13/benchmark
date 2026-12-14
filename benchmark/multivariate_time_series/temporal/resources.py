"""Machine-readable preflight, single-worker locking, watchdog, ledger and cost.

The controller runs one CPU worker, sets BLAS/torch thread variables before the
worker imports torch, samples the worker process-tree RSS at intervals <= 5 s
with psutil and persists an active-time ledger that survives pauses and resumes.
The watchdog is an independent thread: a breach is recorded continuously and the
training loop checks that flag between bounded operations and preserves the
preceding complete recovery state when it stops mid-epoch.
"""

from __future__ import annotations

import contextvars
import errno
import importlib.util
import json
import math
import uuid
import os
import statistics
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from benchmark.nograph_baseline.data import iso_now

from . import artifacts, protocol

THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
REQUIRED_DEPENDENCIES = ("numpy", "pandas", "pyarrow", "torch", "psutil")


class ResourceError(RuntimeError):
    """Raised when resource evidence or a controller limit cannot be honoured."""


def configure_threads() -> Dict[str, str]:
    """Set every BLAS/torch thread variable before the worker imports torch."""
    for name in THREAD_VARIABLES:
        os.environ[name] = "1"
    return {name: os.environ[name] for name in THREAD_VARIABLES}


def dependency_report(
    missing: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Return per-dependency availability; ``missing`` injects a fixture failure."""
    injected = set(missing or ())
    found: Dict[str, Any] = {}
    for name in REQUIRED_DEPENDENCIES:
        present = name not in injected and importlib.util.find_spec(name) is not None
        found[name] = {"status": "pass" if present else "fail", "available": present}
    return found


def resource_availability(
    *,
    memory_available_bytes: Optional[int] = None,
    disk_free_bytes: Optional[int] = None,
    psutil_available: Optional[bool] = None,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Return the section-6 startup resource check."""
    memory = memory_available_bytes
    disk = disk_free_bytes
    psutil_present = (
        psutil_available
        if psutil_available is not None
        else importlib.util.find_spec("psutil") is not None
    )
    if memory is None or disk is None:
        try:
            import psutil

            if memory is None:
                memory = int(psutil.virtual_memory().available)
            if disk is None:
                target = Path(output_path) if output_path is not None else Path.cwd()
                root = target
                while not root.exists() and root != root.parent:
                    root = root.parent
                disk = int(psutil.disk_usage(str(root)).free)
        except Exception as exc:  # pragma: no cover - psutil absent
            return {
                "status": "fail",
                "reason": f"resource measurement is unavailable: {type(exc).__name__}: {exc}",
                "memory_available_bytes": memory,
                "disk_free_bytes": disk,
                "psutil_available": psutil_present,
            }
    checks = {
        "available_memory": {
            "value": memory,
            "minimum": protocol.AVAILABLE_MEMORY_MIN_BYTES,
            "status": "pass"
            if memory is not None and memory >= protocol.AVAILABLE_MEMORY_MIN_BYTES
            else "fail",
        },
        "free_disk": {
            "value": disk,
            "minimum": protocol.DISK_FREE_MIN_BYTES,
            "status": "pass"
            if disk is not None and disk >= protocol.DISK_FREE_MIN_BYTES
            else "fail",
        },
        "rss_monitoring": {
            "value": psutil_present,
            "status": "pass" if psutil_present else "fail",
            "reason": None if psutil_present else "psutil is required for RSS sampling",
        },
    }
    failed = [name for name, check in checks.items() if check["status"] != "pass"]
    return {
        "status": "pass" if not failed else "fail",
        "checks": checks,
        "failed": failed,
        "memory_available_bytes": memory,
        "disk_free_bytes": disk,
        "psutil_available": psutil_present,
        "memory_stop_bytes": protocol.MEMORY_STOP_BYTES,
        "monitor_interval_seconds": protocol.MONITOR_INTERVAL_SECONDS,
    }


# -- locking ----------------------------------------------------------------
@contextmanager
def _file_lock(path: Path):
    """Serialize short filesystem transactions through a stable lock file."""
    with path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            def acquire():
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            def acquire():
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

        for attempt in range(50):
            try:
                acquire()
                break
            except OSError as exc:
                if exc.errno not in {errno.EACCES, errno.EAGAIN} or attempt == 49:
                    raise
                time.sleep(0.02)
        # Closing the handle releases the OS lock, including on exceptions.
        yield


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        # Signal 0 is CTRL_C_EVENT on Windows.
        import psutil

        return psutil.pid_exists(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # pragma: no cover - another user's process
        return True
    except OSError:  # pragma: no cover - platform dependent
        return False
    return True


def worker_lock_path(ledger_path: Path) -> Path:
    ledger = ledger_path.resolve()
    return ledger.with_name(ledger.name + ".worker.lock")


def _lock_guard_path(path: Path) -> Path:
    return path.with_name(path.name + ".guard")


def inspect_lock(path: Path) -> Dict[str, Any]:
    """Return the current owner state of a worker lock file."""
    path = Path(path)
    if path.exists():
        with _file_lock(_lock_guard_path(path)):
            return _inspect_lock(path)
    return {"status": "free", "path": str(path)}


def _inspect_lock(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {"status": "free", "path": str(path)}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "status": "stale",
            "path": str(path),
            "reason": f"lock file is unreadable: {type(exc).__name__}: {exc}",
        }
    pid = int(payload.get("pid", 0))
    alive = _pid_alive(pid)
    return {
        "status": "held" if alive else "stale",
        "path": str(path),
        "owner": payload,
        "pid": pid,
        "pid_alive": alive,
    }


class WorkerLock:
    """One-process worker lock with explicit PID identity and stale handling."""

    def __init__(self, path: Path, owner: Mapping[str, Any]):
        self.path = Path(path)
        self.owner = dict(owner)
        self.acquired = False
        self.state: Dict[str, Any] = {}

    def acquire(self, *, takeover_stale: bool = False) -> Dict[str, Any]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _file_lock(_lock_guard_path(self.path)):
            return self._acquire(takeover_stale=takeover_stale)

    def _acquire(self, *, takeover_stale: bool) -> Dict[str, Any]:
        current = _inspect_lock(self.path)
        if current["status"] == "held":
            self.state = {
                **current,
                "status": "conflict",
                "owner_status": current.get("status"),
                "reason": (
                    "another controller holds the worker lock "
                    f"(pid {current.get('pid')}); one worker only"
                ),
            }
            return self.state
        if current["status"] == "stale":
            if not takeover_stale:
                self.state = {
                    **current,
                    "status": "conflict",
                    "owner_status": current.get("status"),
                    "reason": (
                        "the worker lock records a dead owner; remove the stale "
                        "lock explicitly with --takeover-stale before starting"
                    ),
                }
                return self.state
            try:
                self.path.unlink()
            except FileNotFoundError:  # pragma: no cover - race
                pass
        payload = {
            **self.owner,
            "pid": os.getpid(),
            "created": iso_now(),
        }
        try:
            descriptor = os.open(
                self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644
            )
        except FileExistsError:
            current = _inspect_lock(self.path)
            self.state = {
                **current,
                "status": "conflict",
                "owner_status": current.get("status"),
                "reason": "another controller acquired the worker lock concurrently",
            }
            return self.state
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        self.acquired = True
        self.state = {"status": "acquired", "path": str(self.path), "owner": payload}
        return self.state

    def release(self) -> None:
        if not self.acquired:
            return
        with _file_lock(_lock_guard_path(self.path)):
            current = _inspect_lock(self.path)
            if current.get("owner") == self.state.get("owner"):
                self.path.unlink(missing_ok=True)
        self.acquired = False

    def __enter__(self) -> "WorkerLock":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.release()


# -- ledger -----------------------------------------------------------------
class Ledger:
    """Persistent batch active-time ledger.

    Paused wall-clock time with no worker process is never counted: only
    measured execution durations (including failed, interrupted and replayed
    work) accumulate.
    """

    VERSION = 1

    @staticmethod
    def _sidecar_paths(path: Path) -> tuple[Path, Path]:
        return (
            path.with_name(path.name + ".lock"),
            path.with_name(path.name + ".pending-bill.json"),
        )

    @classmethod
    def bookkeeping_paths(cls, path: Path) -> tuple[Path, ...]:
        path = path.resolve()
        worker_lock = worker_lock_path(path)
        return (path, *cls._sidecar_paths(path), worker_lock, _lock_guard_path(worker_lock))

    def __init__(self, path: Path, batch_id: str, *, require_existing: bool = False):
        self.path = Path(path).resolve()
        self._lock_path, self._pending_bill = self._sidecar_paths(self.path)
        self.batch_id = batch_id
        self._persisted = require_existing or self.path.is_file()
        if self._persisted:
            with _file_lock(self._lock_path):
                self.payload = self._load(require_existing=True)
        else:
            self.payload = self._new_payload()

    def _load(self, *, require_existing: bool = False) -> Dict[str, Any]:
        if self.path.exists():
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ResourceError(f"{self.path}: ledger must be a JSON object")
            if type(payload.get("version")) is not int or payload["version"] != self.VERSION:
                raise ResourceError(
                    f"{self.path}: ledger version {payload.get('version')!r} is not "
                    f"{self.VERSION}"
                )
            for field in ("batch_id", "ledger_id"):
                if not isinstance(payload.get(field), str) or not payload[field].strip():
                    raise ResourceError(f"{self.path}: ledger requires a stored {field}")
            if payload["batch_id"] != self.batch_id:
                raise ResourceError(
                    f"{self.path}: ledger belongs to batch {payload['batch_id']!r}, "
                    f"not {self.batch_id!r}"
                )
            payload.setdefault("debit_registry", [])
            if not isinstance(payload.get("entries"), list):
                raise ResourceError(f"{self.path}: ledger entries must be a list")
            if not isinstance(payload["debit_registry"], list):
                raise ResourceError(f"{self.path}: debit registry must be a list")
            for item in payload["debit_registry"]:
                if (
                    not isinstance(item, dict)
                    or not isinstance(item.get("debit_id"), str)
                    or not item["debit_id"].strip()
                    or not isinstance(item.get("reason"), str)
                    or not item["reason"].strip()
                    or isinstance(item.get("seconds"), bool)
                    or not isinstance(item.get("seconds"), (int, float))
                    or not math.isfinite(float(item["seconds"]))
                    or item["seconds"] <= 0
                ):
                    raise ResourceError(f"{self.path}: debit registry contains a malformed record")
            allowed = {"measured", "estimated", "replayed", "budget-debit", "transition"}
            execution_ids = set()
            for entry in payload["entries"]:
                if not isinstance(entry, dict) or entry.get("kind") not in allowed:
                    raise ResourceError(f"{self.path}: ledger contains an unknown or malformed entry kind")
                execution_id = entry.get("execution_id")
                if not isinstance(execution_id, str) or not execution_id.strip() or execution_id in execution_ids:
                    raise ResourceError(f"{self.path}: missing or duplicate ledger execution identity")
                execution_ids.add(execution_id)
                seconds = entry.get("seconds")
                if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(float(seconds)) or seconds < 0:
                    raise ResourceError(f"{self.path}: ledger entry has an invalid seconds amount")
                if entry["kind"] == "budget-debit" and (
                    not isinstance(entry.get("debit_id"), str) or not entry["debit_id"].strip()
                    or not isinstance(entry.get("reason"), str) or not entry["reason"].strip()
                    or seconds <= 0
                ):
                    raise ResourceError(f"{self.path}: budget debit needs an ID, positive seconds, and a reason")
            registered = {
                item["debit_id"]: item
                for item in payload["debit_registry"]
            }
            debits = [entry for entry in payload["entries"] if entry["kind"] == "budget-debit"]
            debit_entries = {entry["debit_id"]: entry for entry in debits}
            if len(registered) != len(payload["debit_registry"]) or len(debit_entries) != len(debits):
                raise ResourceError(f"{self.path}: duplicate budget debit identity")
            if set(registered) != set(debit_entries) or any(
                registered[identity].get("seconds") != debit_entries[identity]["seconds"]
                or registered[identity].get("reason") != debit_entries[identity]["reason"]
                for identity in registered
            ):
                raise ResourceError(f"{self.path}: published budget debits were changed or removed")
            self._recover_bill(payload)
            return payload
        if require_existing:
            raise ResourceError(f"{self.path}: existing ledger is unavailable")

    def _new_payload(self) -> Dict[str, Any]:
        return {
            "version": self.VERSION,
            "batch_id": self.batch_id,
            "ledger_id": uuid.uuid4().hex,
            "created": iso_now(),
            "entries": [],
            "debit_registry": [],
        }

    def refresh(self) -> None:
        if not self._persisted and not self.path.is_file():
            return
        with _file_lock(self._lock_path):
            self._refresh()

    def _refresh(self) -> None:
        if not self._persisted and not self.path.is_file():
            return
        payload = self._load(require_existing=True)
        if self._persisted and payload["ledger_id"] != self.payload["ledger_id"]:
            raise ResourceError(f"{self.path}: ledger identity changed")
        self.payload = payload
        self._persisted = True

    @contextmanager
    def _mutation(self):
        # Lock the sidecar, whose inode survives atomic replacement of the ledger.
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _file_lock(self._lock_path):
            self._refresh()
            yield

    def _write(self, payload: Dict[str, Any]) -> None:
        self._publish_json(self.path, payload)
        self.payload = payload
        self._persisted = True
        if self._pending_bill.exists():
            # If cleanup fails, replay of the already committed bill is idempotent.
            try:
                self._pending_bill.unlink()
            except OSError:
                pass

    @staticmethod
    def _publish_json(path: Path, payload: Mapping[str, Any]) -> None:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=".ledger-",
            suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            try:
                json.dump(payload, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
                handle.close()
                os.replace(temporary, path)
            finally:
                handle.close()
                temporary.unlink(missing_ok=True)

    def defer_stopped_fit_bill(self, *, execution_id: str, run_id: str, seconds: float,
                              reason: str) -> Path:
        """Retain the terminal bill when the ledger itself cannot be replaced."""
        with _file_lock(self._lock_path):
            if self._pending_bill.exists():
                raise ResourceError(f"{self.path}: an earlier stopped fit bill still needs publication")
            self._publish_json(self._pending_bill, {
                "ledger_id": self.payload["ledger_id"],
                "batch_id": self.batch_id,
                "execution_id": execution_id,
                "run_id": run_id,
                "seconds": seconds,
                "recorded": iso_now(),
                "note": reason,
            })
        return self._pending_bill

    def _recover_bill(self, payload: Dict[str, Any]) -> None:
        if not self._pending_bill.exists():
            return
        bill = json.loads(self._pending_bill.read_text(encoding="utf-8"))
        if (bill.get("ledger_id") != payload["ledger_id"] or bill.get("batch_id") != self.batch_id
                or not isinstance(bill.get("seconds"), (int, float))
                or not math.isfinite(bill["seconds"]) or bill["seconds"] < 0):
            raise ResourceError(f"{self.path}: invalid deferred fit bill")
        for entry in payload["entries"]:
            if entry["execution_id"] == bill.get("execution_id"):
                if entry["kind"] != "measured" or entry.get("run_id") != bill.get("run_id"):
                    break
                if entry["seconds"] < bill["seconds"] or entry["status"] == "running":
                    entry.update(seconds=max(entry["seconds"], bill["seconds"]), status="paused",
                                 note=bill["note"], recorded=bill["recorded"])
                return
        raise ResourceError(f"{self.path}: deferred fit bill does not match a measured execution")

    def record(
        self,
        *,
        execution_id: str,
        run_id: str,
        seconds: float,
        kind: str = "measured",
        status: str = "completed",
        note: Optional[str] = None,
        replace_existing: bool = True,
        matrix_fit: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        if kind not in {"measured", "estimated", "replayed"}:
            raise ResourceError(f"unsupported ledger entry kind {kind!r}")
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(float(seconds)) or seconds < 0:
            raise ResourceError("ledger seconds must be finite and nonnegative")
        if not isinstance(execution_id, str) or not execution_id.strip():
            raise ResourceError("ledger execution_id must be nonempty")
        seconds = float(seconds)
        entry = {
            "execution_id": execution_id,
            "run_id": run_id,
            "seconds": seconds,
            "kind": kind,
            "status": status,
            "recorded": iso_now(),
            "note": note,
        }
        with self._mutation():
            existing = next((old for old in self.payload["entries"]
                             if old["execution_id"] == execution_id), None)
            if existing is not None:
                if existing["kind"] == "budget-debit":
                    raise ResourceError("measured history cannot replace a budget debit")
                if not replace_existing or existing["kind"] != kind or existing.get("run_id") != run_id:
                    raise ResourceError(f"execution identity {execution_id!r} is already recorded")
                # A late heartbeat cannot reduce an execution's cumulative bill.
                entry["seconds"] = max(existing["seconds"], seconds)
                if existing.get("matrix_fit"):
                    entry["matrix_fit"] = existing["matrix_fit"]
            if matrix_fit is not None:
                key = ("plan_sha256", "tier_id", "slot")
                if any(
                    old is not existing and old.get("matrix_fit")
                    and all(old["matrix_fit"][field] == matrix_fit[field] for field in key)
                    for old in self.payload["entries"]
                ):
                    raise ResourceError("this configured fit matrix slot is already complete")
                entry["matrix_fit"] = dict(matrix_fit)
            entries = [old for old in self.payload["entries"] if old is not existing]
            self._write({**self.payload, "entries": [*entries, entry], "updated": entry["recorded"]})
        return entry

    def register_debit(self, *, debit_id: str, seconds: float, reason: str) -> Dict[str, Any]:
        if not isinstance(debit_id, str) or not debit_id.strip():
            raise ResourceError("debit_id must be a nonempty stable identity")
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(float(seconds)) or seconds <= 0:
            raise ResourceError("budget debit seconds must be positive and finite")
        if not isinstance(reason, str) or not reason.strip():
            raise ResourceError("budget debit reason must be nonempty")
        execution_id = f"budget-debit:{debit_id}"
        entry = {
            "execution_id": execution_id,
            "debit_id": debit_id,
            "run_id": None,
            "seconds": float(seconds),
            "kind": "budget-debit",
            "reason": reason,
            "status": "registered",
            "recorded": iso_now(),
        }
        with self._mutation():
            for existing in self.payload["entries"]:
                if existing.get("debit_id") == debit_id:
                    if existing["kind"] == "budget-debit" and existing["seconds"] == float(seconds) and existing["reason"] == reason:
                        return existing
                    raise ResourceError(f"debit identity {debit_id!r} already exists with different content")
                if existing["execution_id"] == execution_id:
                    raise ResourceError(f"debit execution identity {execution_id!r} is already in use")
            registry_entry = {"debit_id": debit_id, "seconds": float(seconds), "reason": reason}
            self._write({
                **self.payload,
                "entries": [*self.payload["entries"], entry],
                "debit_registry": [*self.payload["debit_registry"], registry_entry],
                "updated": entry["recorded"],
            })
        return entry

    def record_transition(
        self,
        *,
        execution_id: str,
        note: str,
        payload: Mapping[str, Any],
    ) -> Dict[str, Any]:
        """Record one single-use tier transition under the ledger's own lock."""
        if not isinstance(execution_id, str) or not execution_id.strip():
            raise ResourceError("transition execution_id must be nonempty")
        entry = {
            "execution_id": execution_id,
            "run_id": None,
            "seconds": 0.0,
            "kind": "transition",
            "status": "registered",
            "note": note,
            "recorded": iso_now(),
            "transition": dict(payload),
        }
        with self._mutation():
            for existing in self.payload["entries"]:
                if existing.get("execution_id") == execution_id:
                    raise ResourceError(
                        "the tier transition is already used; a fresh run or block "
                        "identity cannot reopen it"
                    )
            self._write(
                {
                    **self.payload,
                    "entries": [*self.payload["entries"], entry],
                    "updated": entry["recorded"],
                }
            )
        return entry

    def active_seconds(self, *, excluding: Optional[str] = None) -> float:
        """Measured + replayed execution seconds (estimates never count)."""
        return float(
            sum(
                entry["seconds"]
                for entry in self.payload["entries"]
                if entry["kind"] in {"measured", "replayed"} and entry["execution_id"] != excluding
            )
        )

    def estimated_seconds(self) -> float:
        return float(
            sum(
                entry["seconds"]
                for entry in self.payload["entries"]
                if entry["kind"] == "estimated"
            )
        )

    def debited_seconds(self) -> float:
        return float(sum(entry["seconds"] for entry in self.payload["entries"] if entry["kind"] == "budget-debit"))

    def effective_used_seconds(self, *, excluding: Optional[str] = None) -> float:
        return self.active_seconds(excluding=excluding) + self.debited_seconds()

    def remaining_seconds(self, limit: float = protocol.BATCH_SECONDS) -> float:
        return max(0.0, float(limit) - self.effective_used_seconds())

    def payload_view(self) -> Dict[str, Any]:
        return {
            "version": self.VERSION,
            "batch_id": self.batch_id,
            "path": str(self.path.resolve()),
            "ledger_id": self.payload.get("ledger_id"),
            "active_seconds": self.active_seconds(),
            "estimated_seconds": self.estimated_seconds(),
            "debited_seconds": self.debited_seconds(),
            "effective_used_seconds": self.effective_used_seconds(),
            "entries": len(self.payload["entries"]),
        }


# -- watchdog ---------------------------------------------------------------
def sample_process_tree_rss(root_pid: int, *, require_complete: bool = False) -> Dict[str, Any]:
    """Sample the RSS of one process and all descendants via psutil."""
    import psutil

    process = psutil.Process(root_pid)
    total = int(process.memory_info().rss)
    processes = 1
    for child in process.children(recursive=True):
        try:
            total += int(child.memory_info().rss)
            processes += 1
        except psutil.Error as exc:
            if require_complete and not isinstance(exc, psutil.NoSuchProcess):
                raise
    return {
        "status": "ok",
        "rss_bytes": total,
        "processes": processes,
        "root_pid": int(root_pid),
        "timestamp": iso_now(),
    }


class WorkerExited(Exception):
    """The controller's sampler verified the worker has exited successfully."""


class Watchdog:
    """Independent RSS/active-time sampler with a cancellation flag."""

    def __init__(
        self,
        *,
        sampler: Callable[[], Mapping[str, Any]],
        clock: Callable[[], float] = time.monotonic,
        interval: float = protocol.MONITOR_INTERVAL_SECONDS,
        limit_bytes: int = protocol.MEMORY_STOP_BYTES,
        started_at: Optional[float] = None,
    ):
        if interval <= 0 or interval > protocol.MONITOR_INTERVAL_SECONDS:
            raise ResourceError(
                "the monitor interval must be positive and at most "
                f"{protocol.MONITOR_INTERVAL_SECONDS} s"
            )
        self.sampler = sampler
        self.clock = clock
        self.interval = float(interval)
        self.limit_bytes = int(limit_bytes)
        self.started_at = clock() if started_at is None else started_at
        self.samples: List[Dict[str, Any]] = []
        self.breach: Optional[Dict[str, Any]] = None
        self.monitor_failure: Optional[Dict[str, Any]] = None
        self.peak_rss_bytes = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def sample_once(self) -> Dict[str, Any]:
        """Take one sample and record a breach or failure while monitoring."""
        timestamp = self.clock()
        try:
            sample = dict(self.sampler())
        except WorkerExited:
            return {"status": "worker_exited"}
        except Exception as exc:  # monitoring failure must pause, not crash
            self.monitor_failure = {
                "reason": "process monitoring failed",
                "error": f"{type(exc).__name__}: {exc}",
                "at": timestamp,
            }
            return {"status": "monitor_failure", **self.monitor_failure}
        if sample.get("status", "ok") != "ok" or "rss_bytes" not in sample:
            self.monitor_failure = {"reason": "process monitoring failed", "sample": sample, "at": timestamp}
            return {"status": "monitor_failure", **self.monitor_failure}
        rss = int(sample["rss_bytes"])
        sample.update(
            {
                "sampled_at": timestamp,
                "active_seconds": max(0.0, timestamp - self.started_at),
                "limit_bytes": self.limit_bytes,
            }
        )
        self.samples.append(sample)
        self.peak_rss_bytes = max(self.peak_rss_bytes, rss)
        if rss > self.limit_bytes:
            self.breach = {
                "reason": "process-tree RSS exceeded the 8 GiB stopping line",
                "rss_bytes": rss,
                "limit_bytes": self.limit_bytes,
                "at": timestamp,
                "active_seconds": sample["active_seconds"],
            }
            return {"status": "breach", **self.breach}
        return {"status": "ok", **sample}

    def _loop(self) -> None:  # pragma: no cover - timing dependent
        while not self._stop.wait(self.interval):
            if self.sample_once()["status"] != "ok":
                return

    def start(self) -> "Watchdog":
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def pause_reason(self) -> Optional[Dict[str, Any]]:
        if self.monitor_failure is not None:
            return dict(self.monitor_failure)
        if self.breach is not None:
            return dict(self.breach)
        return None

    def payload(self) -> Dict[str, Any]:
        return {
            "interval_seconds": self.interval,
            "limit_bytes": self.limit_bytes,
            "samples": self.samples,
            "peak_rss_bytes": self.peak_rss_bytes,
            "breach": self.breach,
            "monitor_failure": self.monitor_failure,
        }


# -- cost gate --------------------------------------------------------------
def steady_state_seconds(history: Sequence[Mapping[str, Any]]) -> Optional[float]:
    """Median complete-epoch wall time over epochs 6..10, or ``None``."""
    observed = {
        int(record["epoch"]): float(record["wall_seconds"])
        for record in history
        if int(record.get("epoch", -1)) in protocol.STEADY_STATE_EPOCHS
        and isinstance(record.get("wall_seconds"), (int, float))
    }
    if len(observed) != len(protocol.STEADY_STATE_EPOCHS):
        return None
    return float(statistics.median(observed[epoch] for epoch in protocol.STEADY_STATE_EPOCHS))


def estimate_fit_seconds(
    steady_seconds: float, *, setup_seconds: float, epochs: int = protocol.EPOCHS
) -> float:
    """Return ``1.3 * (setup + 2*epochs*t)`` (protocol section 6)."""
    return float(
        protocol.COST_RESERVE_FACTOR
        * (max(0.0, float(setup_seconds)) + 2.0 * float(epochs) * float(steady_seconds))
    )


def cost_gate(
    history: Sequence[Mapping[str, Any]],
    *,
    epochs: int = protocol.EPOCHS,
    setup_seconds: float = 0.0,
    spent_seconds: float = 0.0,
    sample_seconds: Optional[float] = None,
    remaining_fits: int = 1,
    outstanding_fits: Optional[int] = None,
    tier_fits_completed: Optional[int] = None,
    tier_fit_limit: Optional[int] = None,
    deduct_seconds: float = 0.0,
    batch_active_seconds: float = 0.0,
    batch_measured_seconds: Optional[float] = None,
    batch_debited_seconds: float = 0.0,
    projection_fit_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluate the 10-epoch sample, single-fit and cumulative batch limits.

    ``outstanding_fits`` is the planner's own remaining matrix for the resolved
    tier.  The projection always uses the larger of it and the caller's
    ``remaining_fits``, so a caller cannot shrink the required estimate.
    ``deduct_seconds`` removes the part of the current trajectory that is already
    charged in the batch ledger, so an already-billed sample is counted once.
    """
    sample_epochs = [
        record for record in history if int(record.get("epoch", -1)) <= protocol.COST_SAMPLE_EPOCHS
    ]
    measured_sample = (
        sample_seconds
        if sample_seconds is not None
        else sum(float(record.get("wall_seconds", 0.0)) for record in sample_epochs)
    )
    steady = steady_state_seconds(history)
    estimate = (
        estimate_fit_seconds(steady, setup_seconds=setup_seconds, epochs=epochs)
        if steady is not None
        else None
    )
    projected_fits = max(
        int(remaining_fits),
        int(outstanding_fits) if outstanding_fits is not None else int(remaining_fits),
    )
    checks: Dict[str, Any] = {}
    reasons: List[str] = []
    checks["sample_complete"] = {
        "value": len(sample_epochs),
        "required": protocol.COST_SAMPLE_EPOCHS,
        "status": "pass"
        if len(sample_epochs) >= protocol.COST_SAMPLE_EPOCHS
        else "incomplete",
    }
    if len(sample_epochs) < protocol.COST_SAMPLE_EPOCHS:
        reasons.append(
            f"cost sample needs {protocol.COST_SAMPLE_EPOCHS} complete epochs, found "
            f"{len(sample_epochs)}; the block is paused before continuing"
        )
    checks["sample_duration"] = {
        "value": measured_sample,
        "limit": protocol.COST_SAMPLE_SECONDS,
        "status": "pass"
        if measured_sample <= protocol.COST_SAMPLE_SECONDS
        else "fail",
    }
    if measured_sample > protocol.COST_SAMPLE_SECONDS:
        reasons.append(
            f"10-epoch sample {measured_sample:.1f}s exceeds "
            f"{protocol.COST_SAMPLE_SECONDS}s"
        )
    if steady is None:
        checks["steady_state"] = {
            "status": "incomplete",
            "reason": "median epoch 6..10 timing is unavailable",
        }
        reasons.append("steady-state epoch 6..10 timing is unavailable")
    else:
        checks["steady_state"] = {
            "status": "pass",
            "median_epoch_seconds": steady,
            "epochs": list(protocol.STEADY_STATE_EPOCHS),
        }
    if estimate is None:
        checks["single_fit"] = {"status": "incomplete"}
        checks["batch"] = {"status": "incomplete"}
    else:
        checks["single_fit"] = {
            "value": spent_seconds + estimate,
            "estimated_seconds": estimate,
            "spent_seconds": spent_seconds,
            "limit": protocol.FIT_SECONDS,
            "status": "pass"
            if spent_seconds + estimate <= protocol.FIT_SECONDS
            else "fail",
        }
        if spent_seconds + estimate > protocol.FIT_SECONDS:
            reasons.append(
                f"estimated single-fit cost {spent_seconds + estimate:.1f}s exceeds "
                f"{protocol.FIT_SECONDS}s"
            )
        projection_estimate = estimate if projection_fit_seconds is None else float(projection_fit_seconds)
        projected = (
            batch_active_seconds
            + projected_fits * projection_estimate
            - max(0.0, min(float(deduct_seconds), projection_estimate))
        )
        checks["batch"] = {
            "projected_seconds": projected,
            "effective_used_seconds": batch_active_seconds,
            "measured_replayed_seconds": batch_measured_seconds,
            "debited_seconds": batch_debited_seconds,
            "remaining_fits": int(remaining_fits),
            "projected_fits": projected_fits,
            "tier_fits_completed": tier_fits_completed,
            "tier_fit_limit": tier_fit_limit,
            "deducted_seconds": max(0.0, min(float(deduct_seconds), estimate)),
            "estimated_seconds": estimate,
            "projection_fit_seconds": projection_estimate,
            "limit": protocol.BATCH_SECONDS,
            "status": "pass" if projected <= protocol.BATCH_SECONDS else "fail",
        }
        if projected > protocol.BATCH_SECONDS:
            reasons.append(
                f"projected block cost {projected:.1f}s plus spent "
                f"{batch_active_seconds:.1f}s exceeds {protocol.BATCH_SECONDS}s"
            )
    statuses = [check["status"] for check in checks.values()]
    if any(status == "fail" for status in statuses):
        status = "fail"
    elif any(status == "incomplete" for status in statuses):
        status = "incomplete"
    else:
        status = "ok"
    return {
        "status": status,
        "epochs": int(epochs),
        "sample_epochs": protocol.COST_SAMPLE_EPOCHS,
        "sample_measured_seconds": measured_sample,
        "steady_state_median_seconds": steady,
        "setup_seconds": max(0.0, float(setup_seconds)),
        "estimate_seconds": estimate,
        "estimate_definition": (
            "1.3 * (setup + 2*epochs*t), t = median complete-epoch wall time over "
            "epochs 6..10"
        ),
        "spent_seconds": spent_seconds,
        "remaining_fits": int(remaining_fits),
        "projected_fits": projected_fits,
        "tier_fits_completed": tier_fits_completed,
        "tier_fit_limit": tier_fit_limit,
        "deducted_seconds": (
            max(0.0, min(float(deduct_seconds), estimate))
            if estimate is not None
            else 0.0
        ),
        "batch_active_seconds": batch_active_seconds,
        "batch_measured_replayed_seconds": batch_measured_seconds,
        "batch_debited_seconds": batch_debited_seconds,
        "batch_effective_used_seconds": batch_active_seconds,
        "batch_limit_seconds": protocol.BATCH_SECONDS,
        "fit_limit_seconds": protocol.FIT_SECONDS,
        "checks": checks,
        "measured": {"sample_seconds": measured_sample, "epoch_median_seconds": steady},
        "estimated": {"fit_seconds": estimate},
        "unknown": (
            []
            if steady is not None
            else ["steady-state cost is unknown until epochs 6..10 are measured"]
        ),
        "reasons": reasons,
    }


def next_tier_projection(
    predecessor_history: Sequence[Mapping[str, Any]],
    *,
    predecessor_epochs: int,
    successor_epochs: int,
    setup_seconds: float,
    remaining_seconds: float,
    outstanding_fits: int,
    tier_fit_limit: int,
    predecessor_measured_seconds: float = 0.0,
) -> Dict[str, Any]:
    """Project a whole successor-tier matrix from predecessor measurements.

    Entering a 600-epoch tier first requires that 400-epoch measurements cover the
    complete 600-epoch matrix against the current remaining balance.
    """
    history = list(predecessor_history)
    complete = (
        len(history) == int(predecessor_epochs)
        and [int(record.get("epoch", -1)) for record in history]
        == list(range(1, int(predecessor_epochs) + 1))
        and all(isinstance(record.get("validation_MSE"), (int, float)) for record in history)
    )
    steady = steady_state_seconds(history)
    estimate = (
        estimate_fit_seconds(steady, setup_seconds=setup_seconds, epochs=successor_epochs)
        if steady is not None
        else None
    )
    projected = (
        outstanding_fits * estimate if estimate is not None else None
    )
    checks = {
        "predecessor_complete": {
            "value": len(history),
            "required": int(predecessor_epochs),
            "status": "pass" if complete else "incomplete",
        },
        "steady_state": {
            "status": "pass" if steady is not None else "incomplete",
            "median_epoch_seconds": steady,
            "epochs": list(protocol.STEADY_STATE_EPOCHS),
        },
        "projection": {
            "status": (
                "incomplete"
                if projected is None
                else ("pass" if projected <= remaining_seconds else "fail")
            ),
            "projected_seconds": projected,
            "remaining_seconds": float(remaining_seconds),
            "outstanding_fits": int(outstanding_fits),
            "tier_fit_limit": int(tier_fit_limit),
            "epochs": int(successor_epochs),
        },
    }
    reasons: List[str] = []
    if not complete:
        reasons.append(
            f"the predecessor tier needs the ordered 1..{predecessor_epochs} history, "
            f"found {len(history)}"
        )
    if steady is None:
        reasons.append("the predecessor steady-state epoch timing is unavailable")
    if projected is not None and projected > remaining_seconds:
        reasons.append(
            f"the projected complete {successor_epochs}-epoch matrix {projected:.1f}s "
            f"exceeds the remaining balance {remaining_seconds:.1f}s"
        )
    statuses = [check["status"] for check in checks.values()]
    status = (
        "fail"
        if any(value == "fail" for value in statuses)
        else ("incomplete" if any(value == "incomplete" for value in statuses) else "ok")
    )
    return {
        "status": status,
        "predecessor_epochs": int(predecessor_epochs),
        "successor_epochs": int(successor_epochs),
        "predecessor_steady_state_median_seconds": steady,
        "predecessor_measured_seconds": float(predecessor_measured_seconds),
        "setup_seconds": max(0.0, float(setup_seconds)),
        "estimate_seconds": estimate,
        "estimate_definition": (
            "1.3 * (setup + 2*E_successor*t), t = predecessor median complete-epoch "
            "wall time over epochs 6..10"
        ),
        "outstanding_fits": int(outstanding_fits),
        "tier_fit_limit": int(tier_fit_limit),
        "projected_seconds": projected,
        "remaining_seconds": float(remaining_seconds),
        "checks": checks,
        "measured": {"epoch_median_seconds": steady},
        "estimated": {"fit_seconds": estimate},
        "reasons": reasons,
    }


# -- preflight --------------------------------------------------------------
def preflight(
    *,
    purpose: str,
    operation: str = "fit",
    data_name: Optional[str] = None,
    model: str = "GRU",
    device: str = "cpu",
    seed: int = 0,
    data_path: Optional[Path] = None,
    run_id: Optional[str] = None,
    output_root: Optional[Path] = None,
    ledger_path: Optional[Path] = None,
    lock_path: Optional[Path] = None,
    additional_lock_path: Optional[Path] = None,
    recovery_path: Optional[Path] = None,
    dependencies_missing: Optional[Sequence[str]] = None,
    memory_available_bytes: Optional[int] = None,
    disk_free_bytes: Optional[int] = None,
    psutil_available: Optional[bool] = None,
    thread_environment: Optional[Mapping[str, Optional[str]]] = None,
    data_identity: Optional[Mapping[str, Any]] = None,
    batch_id: str = "p02-t006",
    require_existing_ledger: bool = False,
    internal_preflight: bool = False,
    repo: Optional[Path] = None,
) -> Dict[str, Any]:
    """Return the machine-readable preflight record.

    The check path never requires real demand data: without a supplied source the
    data identity is explicitly ``not_supplied`` (a failing condition only for a
    formal fit), so ``--help`` and inspection commands stay usable offline.
    """
    protocol.validate_purpose(purpose)
    checks: Dict[str, Any] = {}
    root = Path(repo or artifacts.repo_root())
    protocol_sha = protocol.protocol_content_sha256()
    try:
        protocol_identity = protocol.protocol_identity_payload()
        protocol_error = None
    except protocol.ProtocolError as exc:
        protocol_identity = None
        protocol_error = str(exc)
    checks["protocol"] = {
        "status": "pass" if protocol_identity else "fail",
        "path": str(protocol.P02_PROTOCOL_PATH),
        "sha256": protocol_sha,
        "identity": protocol_identity,
        "version": protocol.SCIENTIFIC_VERSION,
        "reason": protocol_error,
    }
    commit, commit_error = _git_commit(root)
    checks["source"] = {
        "status": "pass" if commit else "fail",
        "commit": commit,
        "dirty": None,
        "reason": commit_error,
    }
    environment = artifacts.capture_environment(device)
    checks["environment"] = {
        "status": "pass",
        "packages": environment["packages"],
        "python": environment["python_version_info"],
        "device": environment["device"],
    }
    dependencies = dependency_report(dependencies_missing)
    failed_dependencies = [
        name for name, entry in dependencies.items() if entry["status"] != "pass"
    ]
    checks["dependencies"] = {
        "status": "pass" if not failed_dependencies else "fail",
        "detail": dependencies,
        "missing": failed_dependencies,
    }
    if device == "cuda":
        cuda = environment.get("cuda")
        checks["environment"]["cuda"] = cuda
        if cuda is None:
            checks["environment"].update(status="fail", reason="CUDA requested but no CUDA device is available")
        else:
            import torch
            try:
                torch.empty(1, device="cuda").fill_(1).item()
                free_bytes, _ = torch.cuda.mem_get_info()
                checks["environment"]["cuda_free_bytes"] = free_bytes
            except RuntimeError as exc:
                checks["environment"].update(status="fail", reason=f"CUDA kernel check failed: {exc}")
    env_threads = dict(thread_environment or {name: os.environ.get(name) for name in THREAD_VARIABLES})
    bad_threads = {
        name: value for name, value in env_threads.items() if str(value) != "1"
    }
    checks["threads"] = {
        "status": "pass" if not bad_threads else "fail",
        "environment": env_threads,
        "required": 1,
        "reason": None
        if not bad_threads
        else (
            "CPU single-thread settings are not established; run the entry point "
            "through its own CLI, which sets BLAS/torch thread variables to 1"
        ),
    }
    if data_identity is not None:
        checks["data"] = {
            "status": "pass",
            "identity": dict(data_identity),
        }
    elif data_path is not None:
        try:
            from . import data as temporal_data

            temporal = temporal_data.load_temporal_data(
                data_name or "", demand_path=Path(data_path)
            )
            checks["data"] = {"status": "pass", "identity": temporal.identity()}
        except Exception as exc:
            checks["data"] = {
                "status": "fail",
                "reason": f"{type(exc).__name__}: {exc}",
            }
    else:
        checks["data"] = {
            "status": "not_supplied" if purpose == "development" else "fail",
            "reason": (
                "no demand source was supplied; an inspection preflight does not "
                "require real data, a formal fit does"
            ),
        }
    if run_id is not None:
        output = (Path(output_root) if output_root is not None else artifacts.default_root(purpose, root)) / run_id
        try:
            artifacts.validate_run_id(run_id)
            artifacts.check_development_namespace(purpose, output, root)
            exists = output.exists()
            checks["output"] = {
                "status": "pass" if not exists else "fail",
                "path": str(output),
                "resolved": str(Path(output).resolve()),
                "fresh": not exists,
                "reason": None if not exists else "output identity already exists",
            }
        except Exception as exc:
            checks["output"] = {
                "status": "fail",
                "path": str(output),
                "reason": f"{type(exc).__name__}: {exc}",
            }
    else:
        checks["output"] = {
            "status": "not_applicable",
            "reason": "no run identity was requested",
        }
    for name, path in (("worker_lock", lock_path), ("additional_worker_lock", additional_lock_path)):
        if path is not None:
            state = inspect_lock(path)
            available = state["status"] in {"free", "stale"}
            checks[name] = {
                "status": "pass" if available else "fail",
                "state": state,
                "reason": None if available else "another controller already owns the single worker lock",
            }
    if lock_path is None:
        checks["worker_lock"] = {
            "status": "not_applicable",
            "reason": "no worker lock was requested",
        }
    checks["resources"] = resource_availability(
        memory_available_bytes=memory_available_bytes,
        disk_free_bytes=disk_free_bytes,
        psutil_available=psutil_available,
        output_path=output_root,
    )
    if recovery_path is not None:
        checks["recovery"] = _check_recovery(Path(recovery_path), ledger_path, batch_id)
    else:
        checks["recovery"] = {
            "status": "not_applicable",
            "reason": "this operation does not resume a parent trajectory",
        }
    if ledger_path is not None and (operation != "preflight" or require_existing_ledger or internal_preflight):
        if require_existing_ledger and not Path(ledger_path).is_file():
            checks["budget"] = {"status": "fail", "reason": "the supplied ledger does not exist"}
        else:
            try:
                ledger = Ledger(Path(ledger_path), batch_id=batch_id)
                used = ledger.effective_used_seconds()
                checks["budget"] = {
                    "status": "pass" if used < protocol.BATCH_SECONDS else "fail",
                    "measured_replayed_seconds": ledger.active_seconds(),
                    "debited_seconds": ledger.debited_seconds(),
                    "estimated_seconds": ledger.estimated_seconds(),
                    "effective_used_seconds": used,
                    "remaining_seconds": ledger.remaining_seconds(),
                    "limit_seconds": protocol.BATCH_SECONDS,
                }
            except Exception as exc:
                checks["budget"] = {"status": "fail", "reason": f"{type(exc).__name__}: {exc}"}
    failing = [
        name
        for name, check in checks.items()
        if check.get("status") in {"fail"}
    ]
    return {
        "kind": "preflight",
        "generated": iso_now(),
        "status": "pass" if not failing else "fail",
        "operation": operation,
        "purpose": purpose,
        "request": {
            "data_name": data_name,
            "model": model,
            "seed": int(seed),
            "run_id": run_id,
            "output_root": str(output_root) if output_root is not None else None,
        },
        "checks": checks,
        "failing_checks": failing,
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "protocol_sha256": protocol_sha,
        "protocol_identity": protocol_identity,
        "thresholds": {
            "available_memory_bytes": protocol.AVAILABLE_MEMORY_MIN_BYTES,
            "free_disk_bytes": protocol.DISK_FREE_MIN_BYTES,
            "rss_stop_bytes": protocol.MEMORY_STOP_BYTES,
            "monitor_interval_seconds": protocol.MONITOR_INTERVAL_SECONDS,
        },
    }


def _git_commit(root: Path) -> tuple[Optional[str], Optional[str]]:
    from benchmark.nograph_baseline import artifacts as nb_artifacts

    commit, error = nb_artifacts.git_command(root, ["rev-parse", "HEAD"])
    return (commit.strip() if commit else None), error


def _check_recovery(
    recovery_path: Path, ledger_path: Optional[Path], batch_id: str,
) -> Dict[str, Any]:
    try:
        from . import checkpoints

        payload = checkpoints.load_last(Path(recovery_path))
        remaining: Optional[float] = None
        if ledger_path is not None and Path(ledger_path).exists():
            remaining = Ledger(ledger_path, batch_id, require_existing=True).remaining_seconds()
        usable = remaining is None or remaining > 0
        return {
            "status": "pass" if usable else "fail",
            "completed_epoch": payload.get("completed_epoch"),
            "updates": payload.get("updates"),
            "remaining_batch_seconds": remaining,
            "reason": None
            if usable
            else "the cumulative batch budget is exhausted; recovery cannot resume",
        }
    except Exception as exc:
        return {"status": "fail", "reason": f"{type(exc).__name__}: {exc}"}


class BatchBudgetExceeded(ResourceError):
    """A live stage has consumed the remaining cumulative batch budget."""


_STAGE_BUDGET = contextvars.ContextVar("temporal_stage_budget", default=None)


def check_stage_budget() -> None:
    """Cancellation point between saved reads, metrics, seeds and inference chunks.

    Native array/file operations finish before the next cancellation point.
    Failure publication runs with this guard detached so evidence can be retained.
    """
    guard = _STAGE_BUDGET.get()
    if guard is not None:
        guard.check()


def stage_accounting() -> Dict[str, Any]:
    guard = _STAGE_BUDGET.get()
    return {"mode": "live-batch" if guard is not None else "offline",
            "limit_seconds": protocol.BATCH_SECONDS if guard is not None else None}


def register_stage_output(run) -> None:
    guard = _STAGE_BUDGET.get()
    if guard is not None:
        guard.outputs.append(run)


def register_stage_report(path: Path) -> None:
    guard = _STAGE_BUDGET.get()
    if guard is not None:
        guard.reports[Path(path)] = Path(path).stat().st_ino


class _StageBudget:
    def __init__(self, ledgers, clock, started, execution_id, name):
        self.ledgers, self.clock, self.started = ledgers, clock, started
        self.execution_id, self.name = execution_id, name
        self.before = [ledger.effective_used_seconds() for ledger in ledgers]
        self.last_refresh = started
        self.tripped = False
        self.outputs = []
        self.reports = {}

    def check(self):
        now = self.clock()
        elapsed = max(0.0, float(now - self.started))
        if now - self.last_refresh >= 1.0:
            for index, ledger in enumerate(self.ledgers):
                ledger.record(execution_id=self.execution_id, run_id=self.name,
                               seconds=elapsed, status="running", note="live stage heartbeat")
                self.before[index] = ledger.effective_used_seconds(excluding=self.execution_id)
            self.last_refresh = now
        self.tripped = self.tripped or any(spent + elapsed >= protocol.BATCH_SECONDS for spent in self.before)
        if self.tripped:
            raise BatchBudgetExceeded("the cumulative live batch budget is exhausted (12 h); stage paused")


def _pause_stage(function, request, directories, guard, exc, repo=None):
    # This runs after detaching cancellation: publishing failure evidence is
    # required even though no further scientific/check work may run.
    from . import checks
    operation = function.__name__.removeprefix("run_")
    consumed = [("saved input", path, "dir") for path in directories]
    consumed.extend((key, request[key], "file") for key in ("ridge_path", "diagnostics_dir")
                    if request.get(key))
    destination = request.get("report_path")
    if destination:
        destination = Path(destination)
        owned = (destination in guard.reports and destination.exists()
                 and destination.stat().st_ino == guard.reports[destination])
        if not owned:
            checks.reject_destination(destination, consumed)
        artifacts.check_development_namespace(request.get("purpose", "development"), destination)
        payload = checks.failure_envelope(operation, argv=request.get("argv") or [],
                                          inputs={"directories": [str(p.resolve()) for p in directories]},
                                          tolerances={}, exc=exc)
        payload["accounting"] = {"mode": "live-batch", "limit_seconds": protocol.BATCH_SECONDS}
        if owned:
            # Only a report exclusively created by THIS invocation can be
            # invalidated if its final publication itself crossed the budget.
            destination.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        else:
            checks.write_report(destination, payload)
        return {"status": "failed", "report_path": str(destination),
                "result": payload["result"], "learning_ready": False,
                "accounting": payload["accounting"]}
    if not guard.outputs:
        root = Path(request["output_root"]) if request.get("output_root") else (
            artifacts.blocks_root(request["purpose"], repo) if operation == "select"
            else artifacts.default_root(request["purpose"], repo))
        identity = str(request["block_id"] if operation == "select" else request["run_id"])
        checks.reject_destination(root / identity, consumed)
        if operation == "select":
            run = artifacts.reserve_block(str(request["block_id"]), purpose=request["purpose"],
                                          operation=operation,
                                          output_root=root, repo=repo)
        else:
            run = artifacts.reserve_run(str(request["run_id"]), purpose=request["purpose"],
                                        operation=operation,
                                        output_root=root, repo=repo)
        guard.outputs.append(run)
    run = guard.outputs[-1]
    payload = {"status": "paused", "operation": operation, "reason": str(exc),
               "accounting": {"mode": "live-batch", "limit_seconds": protocol.BATCH_SECONDS}}
    selection_path = run.path / "selection.json"
    if operation == "select" and selection_path.is_file():
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        selection.update(status="paused", frozen=False)
        selection["selection_sha256"] = protocol.content_sha256(
            {key: value for key, value in selection.items() if key != "selection_sha256"})
        run.write_json("selection.json", selection)
    run.write_json("report.json", payload)
    run.set_status("paused", detail=str(exc))
    artifacts.write_summary(run, f"# {run.run_id}\n\nPaused: {exc}\n")
    return {**payload, "run_dir": str(run.path), "block_dir": str(run.path),
            "report_path": str(run.path / "report.json"), "selection": None}


T006_BATCH_ID = "p02-t006-effective-20261108-01"
T006_LEDGER_ID = "f93290f346bc47e9914be45203c5edc3"
T006_LEDGER_PATH = (
    protocol.p01.REPO_ROOT / "research" / "reports"
    / "p02-t006-execution-20261108-01" / "ledger.json"
)
T008_BATCH_ID = "p02-t008-lstm-v6-20261210-01"
T008_LEDGER_PATH = (
    protocol.p01.REPO_ROOT / "research" / "reports"
    / "p02-t008-execution-20261210-01" / "ledger.json"
)


def _scientific_version_of(plan_or_version: Any) -> str:
    if isinstance(plan_or_version, str):
        return plan_or_version
    return str(getattr(plan_or_version, "scientific_version", ""))


def formal_ledger_path(plan_or_version: Any) -> Path:
    if _scientific_version_of(plan_or_version) == protocol.PARAMETRIC_LSTM_SCIENTIFIC_VERSION:
        return T008_LEDGER_PATH
    return T006_LEDGER_PATH


def formal_batch_id(plan_or_version: Any) -> str:
    if _scientific_version_of(plan_or_version) == protocol.PARAMETRIC_LSTM_SCIENTIFIC_VERSION:
        return T008_BATCH_ID
    return T006_BATCH_ID


def require_t006_ledger(path: Path, batch_id: str) -> Ledger:
    if Path(path).resolve() != T006_LEDGER_PATH.resolve() or batch_id != T006_BATCH_ID:
        raise ResourceError("formal region work requires the original T006 ledger path and batch")
    ledger = Ledger(path, batch_id=batch_id, require_existing=True)
    if ledger.payload["ledger_id"] != T006_LEDGER_ID:
        raise ResourceError("formal region work requires the original T006 ledger identity")
    return ledger


def require_t006_budget(budget: Mapping[str, Any]) -> None:
    if (not budget.get("path") or Path(budget["path"]).resolve() != T006_LEDGER_PATH.resolve()
            or budget.get("batch_id") != T006_BATCH_ID
            or budget.get("ledger_id") != T006_LEDGER_ID):
        raise ResourceError("saved evidence does not belong to the original T006 ledger")


def require_t008_ledger(
    path: Path, batch_id: str, *, allow_create: bool = False
) -> Ledger:
    resolved = Path(path).resolve()
    if resolved != T008_LEDGER_PATH.resolve() or batch_id != T008_BATCH_ID:
        raise ResourceError("formal v6 T008 work requires the T008 ledger path and batch")
    if not resolved.is_file():
        if not allow_create:
            raise ResourceError(
                "formal v6 T008 ledger does not exist; run formal preflight first"
            )
        ledger = Ledger(resolved, batch_id=batch_id, require_existing=False)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        with _file_lock(ledger._lock_path):
            if resolved.is_file():
                return Ledger(resolved, batch_id=batch_id, require_existing=True)
            ledger._write(ledger.payload)
        return ledger
    return Ledger(resolved, batch_id=batch_id, require_existing=True)


def require_t008_budget(budget: Mapping[str, Any]) -> None:
    ledger_id = budget.get("ledger_id")
    if (
        not budget.get("path")
        or Path(budget["path"]).resolve() != T008_LEDGER_PATH.resolve()
        or budget.get("batch_id") != T008_BATCH_ID
        or not isinstance(ledger_id, str)
        or not ledger_id.strip()
    ):
        raise ResourceError("saved evidence does not belong to the T008 ledger")
    if T008_LEDGER_PATH.is_file():
        ledger = Ledger(T008_LEDGER_PATH, batch_id=T008_BATCH_ID, require_existing=True)
        if ledger_id != ledger.payload["ledger_id"]:
            raise ResourceError("saved evidence does not belong to the T008 ledger")


def require_formal_ledger(
    plan_or_version: Any, path: Path, batch_id: str, *, allow_create: bool = False
) -> Ledger:
    if _scientific_version_of(plan_or_version) == protocol.PARAMETRIC_LSTM_SCIENTIFIC_VERSION:
        return require_t008_ledger(path, batch_id, allow_create=allow_create)
    return require_t006_ledger(path, batch_id)


def require_formal_budget(plan_or_version: Any, budget: Mapping[str, Any]) -> None:
    if _scientific_version_of(plan_or_version) == protocol.PARAMETRIC_LSTM_SCIENTIFIC_VERSION:
        require_t008_budget(budget)
        return
    require_t006_budget(budget)


def account_stage(function):
    """Enforce and bill live stages; absent original ledgers mean offline checks."""
    import functools
    import inspect

    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        arguments = inspect.signature(function).bind(*args, **kwargs).arguments
        request = arguments.get("request") or arguments
        formal_region = (
            request.get("purpose") == "formal" and bool(request.get("plan"))
        )
        plan = None
        if formal_region:
            from . import plan as temporal_plan

            plan, _ = temporal_plan.resolve_request(request)
            temporal_plan.require_formal_region_plan(plan)
            if (
                function.__name__ == "run_preflight"
                and not request.get("internal_preflight")
                and protocol.is_parametric_version(plan.scientific_version)
                and (
                    request.get("data_name") != plan.dataset
                    or str(request.get("model", "GRU")) != plan.model
                )
            ):
                label = (
                    "v5"
                    if plan.scientific_version == protocol.PARAMETRIC_GRU_SCIENTIFIC_VERSION
                    else "v6"
                )
                raise protocol.ProtocolError(f"formal data/model differs from {label} plan")
            allow_create = (
                function.__name__ == "run_preflight"
                and not request.get("internal_preflight")
            )
            official = require_formal_ledger(
                plan,
                Path(request.get("ledger_path") or formal_ledger_path(plan)),
                request.get("batch_id") or formal_batch_id(plan),
                allow_create=allow_create,
            )
            request = {
                **request, "ledger_path": str(official.path),
                "batch_id": official.batch_id, "ledger_explicit": True,
            }
            arguments["request"] = request
            args, kwargs = (), arguments
        if function.__name__ == "run_preflight" and request.get("internal_preflight"):
            return function(*args, **kwargs)
        clock = request.get("accounting_clock") or time.monotonic
        started = clock()
        directories = []
        for key in ("run_dir", "run_a", "run_b", "block_dir"):
            if request.get(key):
                directories.append(Path(request[key]))
        directories.extend(Path(path) for path in request.get("candidates", []))
        for key in ("a_runs", "b_runs"):
            directories.extend(Path(path) for path in (request.get(key) or {}).values())
        # Include a selection's linked winner even when omitted from run arguments.
        if request.get("block_dir"):
            try:
                selection = json.loads((Path(request["block_dir"]) / "selection.json").read_text(encoding="utf-8"))
                winner = (selection.get("winner") or {}).get("run_dir")
                if winner:
                    directories.append(Path(winner))
            except (OSError, ValueError, TypeError):
                pass  # the stage retains responsibility for malformed input
        budgets = []
        for directory in directories:
            config = directory / "config.json"
            if config.is_file():
                try:
                    document = json.loads(config.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if formal_region and (document.get("operation") in {"fit", "resume", "report"}):
                    require_formal_budget(plan, document.get("budget") or {})
                if document.get("budget"):
                    budgets.append(document["budget"])
        explicit = request.get("ledger_path")
        if explicit and (function.__name__ != "run_preflight" or request.get("ledger_explicit")):
            if not Path(explicit).is_file():
                raise ResourceError("explicit live batch ledger is unavailable")
            budgets.append({"path": explicit, "batch_id": request.get("batch_id", "p02-t006")})
        live = {str(Path(item["path"]).resolve()): item for item in budgets
                if item.get("path") and Path(item["path"]).is_file()}
        ledgers = []
        for path, budget in live.items():
            resolved = Path(path)
            if any(resolved == directory.resolve() or directory.resolve() in resolved.parents for directory in directories):
                raise ResourceError("batch accounting ledger must be outside consumed evidence directories")
            ledgers.append(Ledger(resolved, batch_id=budget["batch_id"]))
        execution_id = f"{function.__name__}@{uuid.uuid4().hex}"
        guard = None if function.__name__ == "run_preflight" else _StageBudget(
            ledgers, clock, started, execution_id, function.__name__
        )
        token = _STAGE_BUDGET.set(guard if ledgers else None)
        state = "failed"
        try:
            check_stage_budget()  # exhausted batches never enter the stage
            result = function(*args, **kwargs)
            check_stage_budget()  # includes final output/publication time
            if function.__name__ == "run_preflight" and ledgers:
                elapsed = max(0.0, float(clock() - started))
                ledger = ledgers[0]
                ledger.refresh()
                if ledger.effective_used_seconds() + elapsed >= protocol.BATCH_SECONDS:
                    budget_check = result.get("checks", {}).get("budget", {})
                    budget_check.update(
                        status="fail",
                        reason="the measured standalone preflight exhausted the cumulative batch budget",
                        effective_used_seconds=ledger.effective_used_seconds() + elapsed,
                        remaining_seconds=0.0,
                    )
                    if "budget" not in result.get("failing_checks", []):
                        result.setdefault("failing_checks", []).append("budget")
                    result["status"] = "fail"
                result["accounting"] = {
                    "mode": "metered-standalone-preflight",
                    "execution_id": execution_id,
                    "measured_seconds": elapsed,
                    "measured_replayed_seconds": ledger.active_seconds() + elapsed,
                    "debited_seconds": ledger.debited_seconds(),
                    "estimated_seconds": ledger.estimated_seconds(),
                    "effective_used_seconds": ledger.effective_used_seconds() + elapsed,
                    "remaining_seconds": max(0.0, protocol.BATCH_SECONDS - ledger.effective_used_seconds() - elapsed),
                }
            else:
                result["accounting"] = stage_accounting()
            state = str(result.get("status", "completed"))
            return result
        except BatchBudgetExceeded as exc:
            if function.__name__ == "run_preflight":
                raise
            _STAGE_BUDGET.set(None)
            state = "paused"
            return _pause_stage(function, request, directories, guard, exc, arguments.get("repo"))
        finally:
            _STAGE_BUDGET.reset(token)
            elapsed = max(0.0, float(clock() - started))
            for ledger in ledgers:
                ledger.record(execution_id=execution_id, run_id=function.__name__,
                               seconds=elapsed, status=state,
                               note=("standalone preflight elapsed time including failure" if function.__name__ == "run_preflight"
                                     else "active selection/diagnostic/report/check work including failure publication"))
    return wrapped


def record_helper_cost(*, ledger_path: Path, batch_id: str, execution_id: str,
                       seconds: float, reason: str) -> Dict[str, Any]:
    """Record measured elapsed time for a standalone non-fit helper operation."""
    if not isinstance(reason, str) or not reason.strip():
        raise ResourceError("helper cost reason must be nonempty")
    if not isinstance(execution_id, str) or not execution_id.strip():
        raise ResourceError("helper execution_id must be nonempty and stable")
    ledger = Ledger(ledger_path, batch_id=batch_id, require_existing=True)
    return ledger.record(
        execution_id=execution_id, run_id=f"helper:{reason}", seconds=seconds,
        status="completed", note=reason, replace_existing=False,
    )
