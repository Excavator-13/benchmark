"""独立 T008 EvolveGCN-H 累计账本、单 worker 锁、资源门、监控看门狗与成本外推。"""

from __future__ import annotations

import contextvars
import errno
import importlib.util
import json
import math
import os
import statistics
import tempfile
import threading
import time
import uuid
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

T008_EVOLVEGCNH_BATCH_ID = "p02-t008-evolvegcn-h-v1-20261211-01"
T008_EVOLVEGCNH_LEDGER_PATH = (
    protocol.p01.REPO_ROOT
    / "research"
    / "reports"
    / "p02-t008-evolvegcn-h-execution-20261211-01"
    / "ledger.json"
)

FORBIDDEN_T006_BATCH_ID = "p02-t006-effective-20261108-01"
FORBIDDEN_T006_LEDGER_PATH = (
    protocol.p01.REPO_ROOT
    / "research"
    / "reports"
    / "p02-t006-execution-20261108-01"
    / "ledger.json"
)
FORBIDDEN_T008_LSTM_BATCH_ID = "p02-t008-lstm-v6-20261210-01"
FORBIDDEN_T008_LSTM_LEDGER_PATH = (
    protocol.p01.REPO_ROOT
    / "research"
    / "reports"
    / "p02-t008-execution-20261210-01"
    / "ledger.json"
)


class ResourceError(RuntimeError):
    """资源不足、跨账本冲突或监控/锁异常时抛出。"""


def configure_threads() -> Dict[str, str]:
    for name in THREAD_VARIABLES:
        os.environ[name] = "1"
    return {name: os.environ[name] for name in THREAD_VARIABLES}


def dependency_report(missing: Optional[Sequence[str]] = None) -> Dict[str, Any]:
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
        except Exception as exc:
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


@contextmanager
def _file_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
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
        yield


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import psutil

        return psutil.pid_exists(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def worker_lock_path(ledger_path: Path) -> Path:
    ledger = Path(ledger_path).resolve()
    return ledger.with_name(ledger.name + ".worker.lock")


def _lock_guard_path(path: Path) -> Path:
    return path.with_name(path.name + ".guard")


def inspect_lock(path: Path) -> Dict[str, Any]:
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
    """单进程独占 worker 锁。"""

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
                    f"another controller holds the worker lock (pid {current.get('pid')}); one worker only"
                ),
            }
            return self.state
        if current["status"] == "stale":
            if not takeover_stale:
                self.state = {
                    **current,
                    "status": "conflict",
                    "owner_status": current.get("status"),
                    "reason": "the worker lock records a dead owner; pass --takeover-stale explicitly",
                }
                return self.state
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass
        payload = {**self.owner, "pid": os.getpid(), "created": iso_now()}
        try:
            descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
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


class Ledger:
    """持久化批次有效墙钟账本。"""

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
        self.batch_id = str(batch_id)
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
                raise ResourceError(f"{self.path}: unsupported ledger version {payload.get('version')!r}")
            if payload.get("batch_id") != self.batch_id:
                raise ResourceError(
                    f"{self.path}: ledger batch_id is {payload.get('batch_id')!r}, expected {self.batch_id!r}"
                )
            ledger_id = payload.get("ledger_id")
            if not isinstance(ledger_id, str) or not ledger_id.strip():
                raise ResourceError(f"{self.path}: ledger is missing a valid ledger_id")
            if not isinstance(payload.get("entries"), list) or not isinstance(
                payload.get("debit_registry"), list
            ):
                raise ResourceError(f"{self.path}: ledger entries/debit_registry are malformed")
            if self._pending_bill.is_file():
                pending = json.loads(self._pending_bill.read_text(encoding="utf-8"))
                self._merge_pending(payload, pending)
                self._write(payload)
                self._pending_bill.unlink(missing_ok=True)
            return payload
        if require_existing:
            raise ResourceError(f"{self.path}: required batch ledger does not exist")
        return self._new_payload()

    def _new_payload(self) -> Dict[str, Any]:
        return {
            "version": self.VERSION,
            "batch_id": self.batch_id,
            "ledger_id": uuid.uuid4().hex,
            "limit_seconds": protocol.BATCH_SECONDS,
            "created": iso_now(),
            "entries": [],
            "debit_registry": [],
        }

    @staticmethod
    def _merge_pending(payload: Dict[str, Any], pending: Mapping[str, Any]) -> None:
        if pending.get("ledger_id") != payload.get("ledger_id"):
            return
        entry = dict(pending.get("entry") or {})
        execution_id = entry.get("execution_id")
        if not execution_id:
            return
        existing = next(
            (item for item in payload["entries"] if item.get("execution_id") == execution_id),
            None,
        )
        if existing is not None:
            entry["seconds"] = max(float(existing.get("seconds", 0.0)), float(entry.get("seconds", 0.0)))
            if existing.get("matrix_fit") and not entry.get("matrix_fit"):
                entry["matrix_fit"] = existing["matrix_fit"]
            payload["entries"] = [item for item in payload["entries"] if item is not existing]
        payload["entries"].append(entry)
        payload["updated"] = entry.get("recorded", iso_now())

    def _write(self, payload: Mapping[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(
            prefix=self.path.name + ".", suffix=".tmp", dir=str(self.path.parent)
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(dict(payload), handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
            self.payload = dict(payload)
            self._persisted = True
        except BaseException:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise

    @contextmanager
    def _mutation(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _file_lock(self._lock_path):
            if self._persisted or self.path.exists():
                self.payload = self._load(require_existing=True)
            else:
                self._write(self.payload)
            yield

    def record(
        self,
        *,
        execution_id: str,
        run_id: Optional[str],
        seconds: float,
        kind: str = "measured",
        status: str = "completed",
        note: str = "",
        matrix_fit: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        if kind not in {"measured", "replayed", "estimated"}:
            raise ResourceError(f"unsupported billing entry kind {kind!r}")
        if not math.isfinite(float(seconds)) or float(seconds) < 0:
            raise ResourceError(f"ledger entry seconds must be finite nonnegative, got {seconds!r}")
        entry: Dict[str, Any] = {
            "execution_id": str(execution_id),
            "run_id": run_id,
            "seconds": float(seconds),
            "kind": kind,
            "status": status,
            "note": note,
            "recorded": iso_now(),
        }
        with self._mutation():
            existing = next(
                (item for item in self.payload["entries"] if item.get("execution_id") == execution_id),
                None,
            )
            if existing is not None:
                entry["seconds"] = max(float(existing["seconds"]), float(seconds))
                if existing.get("matrix_fit"):
                    entry["matrix_fit"] = existing["matrix_fit"]
            if matrix_fit is not None:
                key = ("plan_sha256", "tier_id", "slot")
                if any(
                    old is not existing
                    and old.get("matrix_fit")
                    and all(old["matrix_fit"].get(field) == matrix_fit.get(field) for field in key)
                    for old in self.payload["entries"]
                ):
                    raise ResourceError("this configured fit matrix slot is already complete")
                entry["matrix_fit"] = dict(matrix_fit)
            entries = [old for old in self.payload["entries"] if old is not existing]
            self._write(
                {**self.payload, "entries": [*entries, entry], "updated": entry["recorded"]}
            )
        return entry

    def register_debit(self, *, debit_id: str, seconds: float, reason: str) -> Dict[str, Any]:
        if not isinstance(debit_id, str) or not debit_id.strip():
            raise ResourceError("debit_id must be a nonempty stable identity")
        if (
            isinstance(seconds, bool)
            or not isinstance(seconds, (int, float))
            or not math.isfinite(float(seconds))
            or seconds <= 0
        ):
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
                    if (
                        existing["kind"] == "budget-debit"
                        and existing["seconds"] == float(seconds)
                        and existing["reason"] == reason
                    ):
                        return existing
                    raise ResourceError(
                        f"debit identity {debit_id!r} already exists with different content"
                    )
                if existing["execution_id"] == execution_id:
                    raise ResourceError(
                        f"debit execution identity {execution_id!r} is already in use"
                    )
            registry_entry = {"debit_id": debit_id, "seconds": float(seconds), "reason": reason}
            self._write(
                {
                    **self.payload,
                    "entries": [*self.payload["entries"], entry],
                    "debit_registry": [*self.payload["debit_registry"], registry_entry],
                    "updated": entry["recorded"],
                }
            )
        return entry

    def record_transition(
        self, *, execution_id: str, note: str, payload: Mapping[str, Any]
    ) -> Dict[str, Any]:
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
                        "the tier transition is already used; a fresh run or block identity cannot reopen it"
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
        return float(
            sum(
                entry["seconds"]
                for entry in self.payload["entries"]
                if entry["kind"] in {"measured", "replayed"} and entry["execution_id"] != excluding
            )
        )

    def estimated_seconds(self) -> float:
        return float(
            sum(entry["seconds"] for entry in self.payload["entries"] if entry["kind"] == "estimated")
        )

    def debited_seconds(self) -> float:
        return float(
            sum(entry["seconds"] for entry in self.payload["entries"] if entry["kind"] == "budget-debit")
        )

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


# -- watchdog & cost gate ---------------------------------------------------
def sample_process_tree_rss(root_pid: int) -> Dict[str, Any]:
    import psutil

    process = psutil.Process(root_pid)
    total = int(process.memory_info().rss)
    processes = 1
    for child in process.children(recursive=True):
        try:
            total += int(child.memory_info().rss)
            processes += 1
        except psutil.Error:
            continue
    return {
        "status": "ok",
        "rss_bytes": total,
        "processes": processes,
        "root_pid": int(root_pid),
        "timestamp": iso_now(),
    }


class WorkerExited(Exception):
    """被监控 worker 正常退出。"""


class Watchdog:
    """进程树 RSS 与运行时长看门狗。"""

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
                f"the monitor interval must be positive and <= {protocol.MONITOR_INTERVAL_SECONDS} s"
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
        timestamp = self.clock()
        try:
            sample = dict(self.sampler())
        except WorkerExited:
            return {"status": "worker_exited"}
        except Exception as exc:
            self.monitor_failure = {
                "reason": "process monitoring failed",
                "error": f"{type(exc).__name__}: {exc}",
                "at": timestamp,
            }
            return {"status": "monitor_failure", **self.monitor_failure}
        if sample.get("status", "ok") != "ok" or "rss_bytes" not in sample:
            self.monitor_failure = {
                "reason": "process monitoring failed",
                "sample": sample,
                "at": timestamp,
            }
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


def steady_state_seconds(history: Sequence[Mapping[str, Any]]) -> Optional[float]:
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
    steady_seconds: float, *, setup_seconds: float, epochs: int = protocol.DEFAULT_EPOCHS
) -> float:
    return float(
        protocol.COST_RESERVE_FACTOR
        * (max(0.0, float(setup_seconds)) + 2.0 * float(epochs) * float(steady_seconds))
    )


def cost_gate(
    history: Sequence[Mapping[str, Any]],
    *,
    epochs: int = protocol.DEFAULT_EPOCHS,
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
        "status": "pass" if len(sample_epochs) >= protocol.COST_SAMPLE_EPOCHS else "incomplete",
    }
    if len(sample_epochs) < protocol.COST_SAMPLE_EPOCHS:
        reasons.append(
            f"cost sample needs {protocol.COST_SAMPLE_EPOCHS} complete epochs, found {len(sample_epochs)}"
        )
    checks["sample_duration"] = {
        "value": measured_sample,
        "limit": protocol.COST_SAMPLE_SECONDS,
        "status": "pass" if measured_sample <= protocol.COST_SAMPLE_SECONDS else "fail",
    }
    if measured_sample > protocol.COST_SAMPLE_SECONDS:
        reasons.append(
            f"10-epoch sample {measured_sample:.1f}s exceeds {protocol.COST_SAMPLE_SECONDS}s"
        )
    effective_fit_estimate = projection_fit_seconds if projection_fit_seconds is not None else estimate
    checks["fit_estimate"] = {
        "value": effective_fit_estimate,
        "limit": protocol.FIT_SECONDS,
        "status": "pass"
        if effective_fit_estimate is not None and effective_fit_estimate <= protocol.FIT_SECONDS
        else ("incomplete" if effective_fit_estimate is None else "fail"),
    }
    if effective_fit_estimate is not None and effective_fit_estimate > protocol.FIT_SECONDS:
        reasons.append(
            f"estimated single fit {effective_fit_estimate:.1f}s exceeds {protocol.FIT_SECONDS}s"
        )
    already_used = max(0.0, float(batch_active_seconds) + float(batch_debited_seconds) - float(deduct_seconds))
    remaining_batch = max(0.0, float(protocol.BATCH_SECONDS) - already_used)
    projected_total = (
        float(effective_fit_estimate) * float(projected_fits)
        if effective_fit_estimate is not None
        else None
    )
    checks["batch_budget"] = {
        "already_used_seconds": already_used,
        "remaining_seconds": remaining_batch,
        "projected_fits": projected_fits,
        "projected_total_seconds": projected_total,
        "limit": protocol.BATCH_SECONDS,
        "status": "pass"
        if projected_total is not None and projected_total <= remaining_batch
        else ("incomplete" if projected_total is None else "fail"),
    }
    if projected_total is not None and projected_total > remaining_batch:
        reasons.append(
            f"projected remaining fits {projected_total:.1f}s exceed remaining batch budget {remaining_batch:.1f}s"
        )
    status = "pass"
    if any(item["status"] == "fail" for item in checks.values()):
        status = "fail"
    elif any(item["status"] == "incomplete" for item in checks.values()):
        status = "incomplete"
    return {
        "status": status,
        "steady_state_median_seconds": steady,
        "setup_seconds": float(setup_seconds),
        "estimate_seconds": estimate,
        "effective_fit_estimate_seconds": effective_fit_estimate,
        "sample_seconds": float(measured_sample),
        "spent_seconds": float(spent_seconds),
        "batch_measured_seconds": batch_measured_seconds,
        "batch_active_seconds": float(batch_active_seconds),
        "batch_debited_seconds": float(batch_debited_seconds),
        "tier_fits_completed": tier_fits_completed,
        "tier_fit_limit": tier_fit_limit,
        "checks": checks,
        "reasons": reasons,
    }


def next_tier_projection(
    history: Sequence[Mapping[str, Any]],
    *,
    predecessor_epochs: int,
    successor_epochs: int,
    setup_seconds: float,
    remaining_seconds: float,
    outstanding_fits: int,
    tier_fit_limit: int,
) -> Dict[str, Any]:
    steady = steady_state_seconds(history)
    if steady is None:
        return {
            "status": "incomplete",
            "reason": "predecessor lacks steady-state epochs 6..10 for projection",
        }
    fit_estimate = estimate_fit_seconds(steady, setup_seconds=setup_seconds, epochs=successor_epochs)
    total_estimate = fit_estimate * float(outstanding_fits)
    ok = fit_estimate <= protocol.FIT_SECONDS and total_estimate <= float(remaining_seconds)
    reasons: List[str] = []
    if fit_estimate > protocol.FIT_SECONDS:
        reasons.append(f"successor fit estimate {fit_estimate:.1f}s exceeds {protocol.FIT_SECONDS}s")
    if total_estimate > float(remaining_seconds):
        reasons.append(
            f"successor matrix {total_estimate:.1f}s exceeds remaining budget {remaining_seconds:.1f}s"
        )
    return {
        "status": "ok" if ok else "insufficient",
        "predecessor_epochs": int(predecessor_epochs),
        "successor_epochs": int(successor_epochs),
        "steady_state_median_seconds": steady,
        "estimated_fit_seconds": fit_estimate,
        "outstanding_fits": int(outstanding_fits),
        "tier_fit_limit": int(tier_fit_limit),
        "projected_matrix_seconds": total_estimate,
        "remaining_seconds": float(remaining_seconds),
        "reasons": reasons,
    }


# -- formal ledger isolation ------------------------------------------------
def _is_forbidden_ledger(resolved: Path, batch_id: str) -> Optional[str]:
    if resolved == FORBIDDEN_T006_LEDGER_PATH.resolve() or batch_id == FORBIDDEN_T006_BATCH_ID:
        return "T006 (p02-t006-effective-20261108-01)"
    if (
        resolved == FORBIDDEN_T008_LSTM_LEDGER_PATH.resolve()
        or batch_id == FORBIDDEN_T008_LSTM_BATCH_ID
    ):
        return "T008-LSTM (p02-t008-lstm-v6-20261210-01)"
    return None


def require_formal_ledger(
    path: Path, batch_id: str, *, allow_create: bool = False
) -> Ledger:
    resolved = Path(path).resolve()
    forbidden = _is_forbidden_ledger(resolved, str(batch_id))
    if forbidden is not None:
        raise ResourceError(
            f"formal T008 EvolveGCN-H work refuses {forbidden} ledger; "
            f"must use {T008_EVOLVEGCNH_BATCH_ID} at {T008_EVOLVEGCNH_LEDGER_PATH}"
        )
    if resolved != T008_EVOLVEGCNH_LEDGER_PATH.resolve() or str(batch_id) != T008_EVOLVEGCNH_BATCH_ID:
        raise ResourceError(
            "formal T008 EvolveGCN-H work requires the dedicated EvolveGCN-H ledger path and batch_id "
            f"{T008_EVOLVEGCNH_BATCH_ID!r}"
        )
    if not resolved.is_file():
        if not allow_create:
            raise ResourceError(
                "formal T008 EvolveGCN-H ledger does not exist; run formal preflight first"
            )
        ledger = Ledger(resolved, batch_id=str(batch_id), require_existing=False)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        with _file_lock(ledger._lock_path):
            if resolved.is_file():
                return Ledger(resolved, batch_id=str(batch_id), require_existing=True)
            ledger._write(ledger.payload)
        return ledger
    return Ledger(resolved, batch_id=str(batch_id), require_existing=True)


def require_formal_budget(budget: Mapping[str, Any]) -> None:
    if not isinstance(budget, Mapping):
        raise ResourceError("saved evidence lacks a valid budget object")
    ledger_id = budget.get("ledger_id")
    raw_path = budget.get("path")
    batch_id = budget.get("batch_id")
    if not raw_path or not isinstance(ledger_id, str) or not ledger_id.strip():
        raise ResourceError("saved evidence does not belong to the T008 EvolveGCN-H ledger")
    resolved = Path(str(raw_path)).resolve()
    forbidden = _is_forbidden_ledger(resolved, str(batch_id))
    if forbidden is not None:
        raise ResourceError(f"saved evidence belongs to forbidden {forbidden} ledger")
    if resolved != T008_EVOLVEGCNH_LEDGER_PATH.resolve() or batch_id != T008_EVOLVEGCNH_BATCH_ID:
        raise ResourceError("saved evidence does not belong to the T008 EvolveGCN-H ledger")
    if T008_EVOLVEGCNH_LEDGER_PATH.is_file():
        ledger = Ledger(
            T008_EVOLVEGCNH_LEDGER_PATH, batch_id=T008_EVOLVEGCNH_BATCH_ID, require_existing=True
        )
        if ledger_id != ledger.payload["ledger_id"]:
            raise ResourceError("saved evidence ledger_id differs from current T008 EvolveGCN-H ledger")


# -- stage accounting guard -------------------------------------------------
class BatchBudgetExceeded(RuntimeError):
    """累计 12 小时墙钟预算耗尽时触发。"""


_STAGE_GUARD: contextvars.ContextVar[Optional["_StageGuard"]] = contextvars.ContextVar(
    "_evolvegcn_stage_guard", default=None
)


class _StageGuard:
    def __init__(self, ledgers: Sequence[Ledger], execution_id: str, name: str, clock: Callable[[], float]):
        self.ledgers = list(ledgers)
        self.execution_id = execution_id
        self.name = name
        self.clock = clock
        self.started = clock()
        self.before = [ledger.effective_used_seconds() for ledger in ledgers]
        self.last_refresh = self.started
        self.tripped = False
        self.outputs: List[Any] = []
        self.reports: Dict[Path, int] = {}

    def check(self) -> None:
        now = self.clock()
        elapsed = max(0.0, float(now - self.started))
        if now - self.last_refresh >= 1.0:
            for index, ledger in enumerate(self.ledgers):
                ledger.record(
                    execution_id=self.execution_id,
                    run_id=self.name,
                    seconds=elapsed,
                    status="running",
                    note="live stage heartbeat",
                )
                self.before[index] = ledger.effective_used_seconds(excluding=self.execution_id)
            self.last_refresh = now
        self.tripped = self.tripped or any(
            spent + elapsed >= protocol.BATCH_SECONDS for spent in self.before
        )
        if self.tripped:
            raise BatchBudgetExceeded("the cumulative live batch budget is exhausted (12 h); stage paused")


def check_stage_budget() -> None:
    guard = _STAGE_GUARD.get()
    if guard is not None:
        guard.check()


def register_stage_output(run: Any) -> None:
    guard = _STAGE_GUARD.get()
    if guard is not None:
        guard.outputs.append(run)


def register_stage_report(path: Path) -> None:
    guard = _STAGE_GUARD.get()
    if guard is not None:
        resolved = Path(path)
        if resolved.exists():
            guard.reports[resolved] = resolved.stat().st_ino


def stage_accounting() -> Dict[str, Any]:
    guard = _STAGE_GUARD.get()
    if guard is None:
        return {"mode": "offline", "limit_seconds": protocol.BATCH_SECONDS}
    return {
        "mode": "live-batch",
        "execution_id": guard.execution_id,
        "limit_seconds": protocol.BATCH_SECONDS,
        "ledgers": [ledger.payload_view() for ledger in guard.ledgers],
    }


def _collect_stage_directories(request: Mapping[str, Any]) -> List[Path]:
    dirs: List[Path] = []
    for key in ("run_dir", "block_dir", "run_a", "run_b", "parent"):
        val = request.get(key)
        if val:
            dirs.append(Path(val))
    for key in ("candidates", "run_dirs"):
        for val in request.get(key) or ():
            dirs.append(Path(val))
    for key in ("a_runs", "b_runs"):
        mapping = request.get(key) or {}
        if isinstance(mapping, Mapping):
            for val in mapping.values():
                dirs.append(Path(val))
    return dirs


def account_stage(function):
    """对非 fit/resume 阶段（preflight/select/diagnose/stage/report/recompute/compare/summarize-shuffled）执行活跃账本校验与计费。"""
    import functools
    import inspect

    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        arguments = inspect.signature(function).bind(*args, **kwargs).arguments
        request = arguments.get("request") or arguments
        purpose = str(request.get("purpose", "development"))
        plan_obj = None
        if purpose == "formal" and request.get("plan"):
            from . import plan as plan_mod

            resolved = plan_mod.resolve_request(request)
            if resolved is not None:
                plan_obj = resolved[0]
                plan_mod.require_formal_plan(plan_obj)
        ledger_path = request.get("ledger_path")
        batch_id = str(request.get("batch_id") or T008_EVOLVEGCNH_BATCH_ID)
        ledgers: List[Ledger] = []
        if purpose == "formal" and plan_obj is not None:
            target_ledger = Path(ledger_path) if ledger_path else T008_EVOLVEGCNH_LEDGER_PATH
            allow_create = function.__name__ == "run_preflight"
            ledgers.append(
                require_formal_ledger(target_ledger, batch_id, allow_create=allow_create)
            )
        elif ledger_path:
            candidate = Path(ledger_path)
            if candidate.is_file():
                ledgers.append(Ledger(candidate, batch_id=batch_id, require_existing=True))
        if not ledgers:
            return function(*args, **kwargs)
        for ledger in ledgers:
            if ledger.effective_used_seconds() >= protocol.BATCH_SECONDS:
                raise BatchBudgetExceeded("cumulative batch budget (12 h) is already exhausted")
        execution_id = f"{function.__name__}:{uuid.uuid4().hex[:12]}"
        name = str(request.get("run_id") or request.get("block_id") or function.__name__)
        guard = _StageGuard(ledgers, execution_id, name, time.monotonic)
        token = _STAGE_GUARD.set(guard)
        status = "completed"
        try:
            return function(*args, **kwargs)
        except BatchBudgetExceeded:
            status = "paused"
            raise
        except BaseException:
            status = "failed"
            raise
        finally:
            elapsed = max(0.0, float(time.monotonic() - guard.started))
            for ledger in ledgers:
                ledger.record(
                    execution_id=execution_id,
                    run_id=name,
                    seconds=elapsed,
                    status=status,
                    note=f"stage {function.__name__}",
                )
            _STAGE_GUARD.reset(token)

    return wrapped
