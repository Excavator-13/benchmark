"""Stage budgets, resource gates and single-worker supervision for T007.

The T007 protocol fixes one worker, CPU single-thread arithmetic, an 8 GiB
process-tree RSS stop sampled at most every five seconds, at least 6 GiB of
available memory and 5 GiB of free disk at startup, a 60-minute trajectory
limit, a 15-minute ten-epoch sample limit and per-granularity cumulative caps.
The measurement helpers stay importable without torch or psutil so saved checks
and fixtures can exercise the gate arithmetic directly.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional

from . import protocol

__all__ = [
    "StageTimeout",
    "ResourceStop",
    "stage_budget",
    "set_stage_budget",
    "clear_stage_budget",
    "check_stage_budget",
    "remaining_stage_seconds",
    "measure_resources",
    "preflight_resource_gate",
    "ResourceMonitor",
    "configure_threads",
    "current_rss_bytes",
]


class StageTimeout(RuntimeError):
    """Raised when a bounded stage exceeds its wall-clock budget."""


class ResourceStop(RuntimeError):
    """Raised when required resource evidence is missing or exceeds a limit."""

    def __init__(self, message: str, detail: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.detail = dict(detail or {})


class _Budget:
    def __init__(self, seconds: Optional[float], label: str):
        self.seconds = None if seconds is None else float(seconds)
        self.label = label
        self.started = time.monotonic()
        self.parent = _active_budget

    def remaining(self) -> Optional[float]:
        if self.seconds is None:
            return None
        return self.seconds - (time.monotonic() - self.started)

    def check(self) -> None:
        if self.parent is not None:
            self.parent.check()
        remaining = self.remaining()
        if remaining is not None and remaining <= 0:
            raise StageTimeout(
                f"stage {self.label!r} exceeded its {self.seconds:g}s budget"
            )


_active_budget: Optional[_Budget] = None


def set_stage_budget(seconds: Optional[float], label: str = "stage") -> None:
    global _active_budget
    _active_budget = _Budget(seconds, label)


def clear_stage_budget() -> None:
    global _active_budget
    _active_budget = None


@contextlib.contextmanager
def stage_budget(seconds: Optional[float], label: str = "stage") -> Iterator[None]:
    global _active_budget
    previous = _active_budget
    _active_budget = _Budget(seconds, label)
    try:
        yield
    finally:
        _active_budget = previous


def check_stage_budget() -> None:
    if _active_budget is not None:
        _active_budget.check()


def remaining_stage_seconds() -> Optional[float]:
    return None if _active_budget is None else _active_budget.remaining()


def current_rss_bytes() -> int:
    try:
        from benchmark.multivariate_time_series.temporal.resources import sample_process_tree_rss

        return int(sample_process_tree_rss(os.getpid(), require_complete=True)["rss_bytes"])
    except Exception as exc:
        raise ResourceStop(
            f"process-tree RSS sampling failed: {exc}",
            {"operation": "sample_process_tree_rss", "error_type": type(exc).__name__},
        ) from exc


def _available_memory_bytes() -> Optional[int]:
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except Exception:  # pragma: no cover
        return None


def measure_resources(path: Optional[Path] = None) -> Dict[str, Any]:
    target = Path(path) if path is not None else protocol.REPO_ROOT
    disk = shutil.disk_usage(target)
    return {
        "available_memory_bytes": _available_memory_bytes(),
        "disk_free_bytes": int(disk.free),
        "rss_bytes": current_rss_bytes(),
        "disk_path": str(target),
        "measured_at": time.time(),
    }


def preflight_resource_gate(
    measurement: Dict[str, Any],
    *,
    limits: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate the startup memory and disk gates from a concrete measurement."""
    effective = dict(limits or protocol.RESOURCE_LIMITS)
    checks: Dict[str, Any] = {}
    problems: List[str] = []
    available = measurement.get("available_memory_bytes")
    required = int(effective["available_memory_bytes"])
    if available is None:
        checks["available_memory"] = {"status": "unavailable", "required_bytes": required}
        problems.append("available memory could not be measured")
    else:
        ok = int(available) >= required
        checks["available_memory"] = {
            "status": "pass" if ok else "fail",
            "available_bytes": int(available),
            "required_bytes": required,
        }
        if not ok:
            problems.append(
                f"available memory {int(available)} < required {required} bytes"
            )
    disk = measurement.get("disk_free_bytes")
    required_disk = int(effective["disk_free_bytes"])
    if disk is None:
        checks["disk_free"] = {"status": "unavailable", "required_bytes": required_disk}
        problems.append("free disk could not be measured")
    else:
        ok = int(disk) >= required_disk
        checks["disk_free"] = {
            "status": "pass" if ok else "fail",
            "free_bytes": int(disk),
            "required_bytes": required_disk,
            "path": measurement.get("disk_path"),
        }
        if not ok:
            problems.append(f"free disk {int(disk)} < required {required_disk} bytes")
    rss = measurement.get("rss_bytes")
    stop_bytes = int(effective["rss_stop_bytes"])
    if rss is None:
        problems.append("process-tree RSS could not be measured")
        checks["startup_rss"] = {"status": "unavailable", "stop_bytes": stop_bytes}
    else:
        over_limit = int(rss) > stop_bytes
        if over_limit:
            problems.append("process-tree RSS already exceeds the stop line")
        checks["startup_rss"] = {
            "status": "fail" if over_limit else "pass",
            "rss_bytes": int(rss),
            "stop_bytes": stop_bytes,
        }
    return {
        "status": "pass" if not problems else "fail",
        "checks": checks,
        "problems": problems,
        "limits": {
            "available_memory_bytes": required,
            "disk_free_bytes": required_disk,
            "rss_stop_bytes": int(effective["rss_stop_bytes"]),
        },
    }


@dataclass
class ResourceMonitor:
    """Sample process-tree RSS without blocking the training thread."""

    stop_bytes: int = int(protocol.RESOURCE_LIMITS["rss_stop_bytes"])
    interval_seconds: float = float(protocol.RESOURCE_LIMITS["monitor_interval_seconds"])
    rss_fn: Callable[[], Optional[int]] = current_rss_bytes
    samples: List[Dict[str, Any]] = field(default_factory=list)
    _thread: Optional[threading.Thread] = None
    _stop: threading.Event = field(default_factory=threading.Event)
    _violation: Optional[Dict[str, Any]] = None

    def __post_init__(self) -> None:
        if not (0 < float(self.interval_seconds) <= 5.0):
            raise protocol.ProtocolError(
                "the RSS sampling interval must be at most 5 seconds"
            )
        if int(self.stop_bytes) <= 0:
            raise protocol.ProtocolError("the RSS stop line must be positive")

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="t007-rss", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.check()
            except ResourceStop:
                return
            self._stop.wait(float(self.interval_seconds))

    def check(self) -> None:
        try:
            rss = self.rss_fn()
            if rss is None:
                raise ResourceStop(
                    "process-tree RSS could not be measured",
                    {"operation": "sample_process_tree_rss"},
                )
            self.samples.append({"at": time.time(), "rss_bytes": rss})
            if rss > self.stop_bytes:
                raise ResourceStop(
                    f"process-tree RSS {rss} exceeds the {self.stop_bytes} byte stop line",
                    {
                        "operation": "sample_process_tree_rss",
                        "rss_bytes": rss,
                        "stop_bytes": self.stop_bytes,
                    },
                )
        except ResourceStop as exc:
            self._violation = {**exc.detail, "error": str(exc)}
            raise

    @property
    def violation(self) -> Optional[Dict[str, Any]]:
        return self._violation

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> "ResourceMonitor":
        self.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.stop()


def configure_threads() -> None:
    """Fix single-thread CPU arithmetic before torch starts."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    try:
        import torch

        torch.set_num_threads(1)
        try:
            if torch.get_num_interop_threads() != 1:
                torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    except ImportError:  # pragma: no cover
        pass
