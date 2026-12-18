"""独立 T013 批次账本、单 worker 锁、资源检查、暂停记录与小图计算探针。"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import shutil
import socket
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from benchmark.evolvegcn_h_comparison import resources as ev_resources

from . import engine, protocol

REQUIRED_DEPENDENCIES: Tuple[str, ...] = (
    "numpy",
    "pandas",
    "pyarrow",
    "torch",
    "psutil",
    "torch_geometric",
    "torch_geometric_temporal",
)


def _read_json(path: Path, default: Any = None) -> Any:
    target = Path(path)
    if not target.is_file():
        return default
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise protocol.T013Error(f"{target}: invalid JSON: {exc}") from exc


def worker_lock_path(ledger_path: Path) -> Path:
    return ev_resources.worker_lock_path(Path(ledger_path))


@contextmanager
def single_worker(
    config: protocol.BacktestConfig,
    operation: str,
    *,
    takeover_stale: bool = False,
):
    """确保整个 T013 批次同一时间只有一个控制器 worker 执行。"""
    config.output_dir.mkdir(parents=True, exist_ok=True)
    lock_path = worker_lock_path(config.ledger_path)
    owner = {
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "purpose": config.purpose,
        "operation": str(operation),
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
    }
    lock = ev_resources.WorkerLock(lock_path, owner)
    state = lock.acquire(takeover_stale=takeover_stale)
    if state.get("status") != "acquired":
        record_pause(config.output_dir, operation, "worker_lock_conflict", state)
        raise protocol.T013Paused("worker_lock_conflict", state)
    try:
        yield lock
    finally:
        lock.release()


def append_command_log(output_dir: Path, stage: str, argv: Optional[Sequence[str]]) -> None:
    import sys

    record = {
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "stage": str(stage),
        "argv": [str(v) for v in argv] if argv is not None else None,
        "cwd": str(Path.cwd()),
        "python": sys.executable,
        "recorded": protocol.utc_now(),
    }
    path = Path(output_dir) / protocol.DELIVERY_FILES["commands"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def record_pause(
    output_dir: Path,
    stage: str,
    reason: str,
    detail: Optional[Mapping[str, Any]] = None,
) -> Path:
    root = Path(output_dir) / "pauses"
    root.mkdir(parents=True, exist_ok=True)
    payload = {
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "stage": str(stage),
        "reason": str(reason),
        "detail": protocol.safe_json(dict(detail or {})),
        "recorded": protocol.utc_now(),
    }
    stamp = payload["recorded"].replace(":", "-")
    path = root / f"{stage}-{stamp}-{uuid.uuid4().hex[:6]}.json"
    protocol.write_json_atomic(path, payload)
    protocol.write_json_atomic(root / "latest.json", payload)
    return path


def clear_latest_pause(output_dir: Path) -> None:
    latest = Path(output_dir) / "pauses" / "latest.json"
    if latest.is_file():
        try:
            latest.unlink()
        except OSError:
            pass


def record_limits_history(
    config: protocol.BacktestConfig, *, reason: str = "config snapshot"
) -> Dict[str, Any]:
    path = config.output_dir / protocol.DELIVERY_FILES["limits_history"]
    doc = _read_json(path, default=None)
    if doc is None:
        doc = {"history": []}
    entries = list(doc.get("history") or [])
    current = config.limits.payload()
    previous = entries[-1].get("limits") if entries else None
    if previous != current:
        entries.append(
            {
                "recorded": protocol.utc_now(),
                "reason": reason,
                "device": config.device,
                "limits": current,
                "previous_limits": previous,
                "science_sha256": protocol.content_sha256(config.science_snapshot()),
            }
        )
        doc["history"] = entries
        protocol.write_json_atomic(path, doc)
    return doc


class SessionLedger:
    """独立 T013 批次累计墙钟账本（严禁与 T006/T007/T008/T012 账本混用）。"""

    VERSION = 1

    def __init__(
        self,
        path: Path,
        *,
        science_sha256: str,
        ledger_id: Optional[str] = None,
        entries: Optional[List[Dict[str, Any]]] = None,
    ):
        self.path = Path(path).resolve()
        protocol.reject_main_split_artifact(self.path, label="ledger_path")
        self.science_sha256 = str(science_sha256)
        self.ledger_id = ledger_id or uuid.uuid4().hex
        self.entries: List[Dict[str, Any]] = list(entries or [])

    @classmethod
    def load_or_create(
        cls,
        config: protocol.BacktestConfig,
        *,
        require_existing: bool = False,
        explicit_path: Optional[Path] = None,
    ) -> "SessionLedger":
        target = Path(explicit_path) if explicit_path is not None else config.ledger_path
        protocol.reject_main_split_artifact(target, label="ledger")
        science_sha = protocol.content_sha256(config.science_snapshot())
        doc = _read_json(target, default=None)
        if doc is None:
            if require_existing:
                raise protocol.T013Error(f"required T013 ledger is missing: {target}")
            ledger = cls(target, science_sha256=science_sha)
            ledger.write()
            return ledger

        protocol.reject_main_split_artifact(doc, label=f"ledger ({target})")
        if doc.get("scientific_version") != protocol.SCIENTIFIC_VERSION:
            raise protocol.T013Error(
                f"{target}: incompatible ledger scientific_version {doc.get('scientific_version')!r}"
            )
        if doc.get("science_sha256") != science_sha:
            raise protocol.T013Error(
                f"{target}: ledger science_sha256 {doc.get('science_sha256')!r} != configured {science_sha!r}"
            )
        if not doc.get("ledger_id") or not isinstance(doc.get("entries"), list):
            raise protocol.T013Error(f"{target}: malformed ledger payload")
        return cls(
            target,
            science_sha256=science_sha,
            ledger_id=str(doc["ledger_id"]),
            entries=list(doc["entries"]),
        )

    def to_payload(self) -> Dict[str, Any]:
        return {
            "version": self.VERSION,
            "scientific_version": protocol.SCIENTIFIC_VERSION,
            "evidence_role": protocol.EVIDENCE_ROLE,
            "science_sha256": self.science_sha256,
            "ledger_id": self.ledger_id,
            "entries": list(self.entries),
            "total_charged_seconds": self.total_charged_seconds(),
            "updated": protocol.utc_now(),
        }

    def write(self) -> None:
        protocol.write_json_atomic(self.path, self.to_payload())

    def record(
        self,
        *,
        execution_id: str,
        stage: str,
        status: str,
        seconds: float,
        device: str,
        trajectory_id: Optional[str] = None,
        attempt: Optional[int] = None,
        note: str = "",
    ) -> Dict[str, Any]:
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
            raise protocol.T013Error("ledger seconds must be numeric")
        sec = float(seconds)
        if not math.isfinite(sec) or sec < 0.0:
            raise protocol.T013Error(f"ledger seconds must be finite >= 0, got {seconds!r}")
        for existing in self.entries:
            if existing.get("execution_id") == execution_id:
                if existing.get("status") in {"running", "sampled"}:
                    existing.update(
                        {
                            "status": str(status),
                            "seconds": max(sec, float(existing.get("seconds", 0.0))),
                            "note": str(note),
                            "updated": protocol.utc_now(),
                        }
                    )
                    self.write()
                    return existing
                raise protocol.T013Error(f"duplicate terminal ledger execution_id {execution_id!r}")
        entry = {
            "execution_id": str(execution_id),
            "trajectory_id": trajectory_id,
            "attempt": int(attempt) if attempt is not None else None,
            "stage": str(stage),
            "status": str(status),
            "seconds": sec,
            "device": str(device),
            "note": str(note),
            "recorded": protocol.utc_now(),
        }
        self.entries.append(entry)
        self.write()
        return entry

    def total_charged_seconds(self) -> float:
        return float(sum(float(e.get("seconds", 0.0)) for e in self.entries))

    def entries_for_trajectory(self, trajectory_id: str) -> List[Dict[str, Any]]:
        return [dict(e) for e in self.entries if e.get("trajectory_id") == trajectory_id]

    def summary(self) -> Dict[str, Any]:
        return {
            "ledger_id": self.ledger_id,
            "science_sha256": self.science_sha256,
            "entry_count": len(self.entries),
            "total_charged_seconds": self.total_charged_seconds(),
            "entries": list(self.entries),
        }


def dependency_report(missing_override: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    injected = set(missing_override or ())
    checks: Dict[str, Any] = {}
    for name in REQUIRED_DEPENDENCIES:
        available = name not in injected and importlib.util.find_spec(name) is not None
        version = None
        if available:
            try:
                mod = __import__(name)
                version = str(getattr(mod, "__version__", "unknown"))
            except Exception:
                version = "unknown"
        checks[name] = {"available": bool(available), "version": version}
    missing = [name for name, row in checks.items() if not row["available"]]
    return {"status": "pass" if not missing else "fail", "missing": missing, "checks": checks}


def resource_report(
    config: protocol.BacktestConfig,
    *,
    memory_available_bytes: Optional[int] = None,
    disk_free_bytes: Optional[int] = None,
    vram_free_bytes: Optional[int] = None,
) -> Dict[str, Any]:
    """核验宿主机可用 RAM、磁盘与（如启用 CUDA）显存下限。"""
    checks: Dict[str, Any] = {}
    reasons: List[str] = []
    try:
        import psutil

        avail_ram = (
            int(memory_available_bytes)
            if memory_available_bytes is not None
            else int(psutil.virtual_memory().available)
        )
        disk_target = config.output_dir
        while not disk_target.exists() and disk_target != disk_target.parent:
            disk_target = disk_target.parent
        free_disk = (
            int(disk_free_bytes)
            if disk_free_bytes is not None
            else int(shutil.disk_usage(disk_target).free)
        )
        rss = int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception as exc:
        return {
            "status": "fail",
            "reasons": [f"resource probing failed: {type(exc).__name__}: {exc}"],
            "checks": checks,
        }

    ram_ok = avail_ram >= int(config.limits.ram_bytes)
    disk_ok = free_disk >= int(config.limits.disk_bytes)
    checks["ram_available"] = {
        "value": avail_ram,
        "minimum": int(config.limits.ram_bytes),
        "status": "pass" if ram_ok else "fail",
    }
    checks["disk_free"] = {
        "value": free_disk,
        "minimum": int(config.limits.disk_bytes),
        "status": "pass" if disk_ok else "fail",
    }
    checks["process_rss_bytes"] = rss
    if not ram_ok:
        reasons.append(f"available RAM {avail_ram} < limit {config.limits.ram_bytes}")
    if not disk_ok:
        reasons.append(f"free disk {free_disk} < limit {config.limits.disk_bytes}")

    if config.device == "cuda":
        try:
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("torch.cuda.is_available() is False")
            if vram_free_bytes is not None:
                free_vram = int(vram_free_bytes)
                total_vram = free_vram
            else:
                free_vram, total_vram = [int(v) for v in torch.cuda.mem_get_info()]
            vram_ok = free_vram >= int(config.limits.vram_bytes)
            checks["vram_free"] = {
                "value": free_vram,
                "total": total_vram,
                "minimum": int(config.limits.vram_bytes),
                "status": "pass" if vram_ok else "fail",
            }
            if not vram_ok:
                reasons.append(f"free VRAM {free_vram} < limit {config.limits.vram_bytes}")
        except Exception as exc:
            checks["vram_free"] = {"status": "fail", "error": str(exc)}
            reasons.append(f"CUDA VRAM check failed: {exc}")

    return {
        "status": "pass" if not reasons else "fail",
        "checks": checks,
        "reasons": reasons,
    }


def run_compute_probe(device: str) -> Dict[str, Any]:
    """在目标设备执行 CPU/CUDA 小图与三模型算子/稳定 TopK/确定性/有限性探针。"""
    started = time.perf_counter()
    try:
        import torch
        from benchmark.evolvegcn_h_comparison import model as ev_model

        engine.set_determinism(0, protocol.THREADS, device)
        resolved = engine.resolve_device(device)

        # 1. EvolveGCN-H 仅自环探针（N=8, add_self_loops=False, cached=False）
        n = 8
        evo = engine.build_model("EvolveGCNH", num_nodes=n, seed=0, device=device)
        twin = ev_model.EvolveGCNHForecaster(
            num_nodes=n, window_size=6, pred_length=3, add_self_loops=True, cached=False
        ).to(resolved, dtype=torch.float32)
        twin.load_state_dict(evo.state_dict())

        ones = torch.ones((n, 6), dtype=torch.float32, device=resolved)
        with torch.no_grad():
            evo._t013_topk_scratch = []
            summary = evo.recurrent._summarize(ones)  # type: ignore[union-attr]
            sel = evo._t013_topk_scratch[-1]
            stable_topk_order_ok = sel["selected_indices"] == [0, 1, 2, 3, 4, 5]
            select_layer = evo.recurrent.pooling_layer.select  # type: ignore[union-attr]
            score = select_layer.act(
                (ones * select_layer.weight).sum(dim=-1) / select_layer.weight.norm(p=2, dim=-1)
            )
            expected_sum = ones[:6] * score[:6, None]
            stable_topk_values_ok = bool(torch.allclose(summary, expected_sum, atol=1e-6, rtol=1e-5))

        edge_loops = torch.from_numpy(engine.explicit_unit_self_loops_np(n)).to(resolved)
        edge_empty = torch.zeros((2, 0), dtype=torch.long, device=resolved)
        x = (
            torch.arange(2 * n * 6, dtype=torch.float32, device=resolved).reshape(2, n, 6) / 20.0
            + 0.25
        )
        evo.eval()
        twin.eval()
        with torch.no_grad():
            p_loops, _ = evo.forward_sequence(x, edge_loops)  # type: ignore[operator]
            p_auto, _ = twin.forward_sequence(x, edge_empty)
            p_repeat, _ = evo.forward_sequence(x, edge_loops)  # type: ignore[operator]
        identity_conv_ok = bool(torch.allclose(p_loops, p_auto, atol=1e-5, rtol=1e-5))
        evo_det_ok = bool(torch.equal(p_loops, p_repeat))
        evo_finite_ok = bool(torch.isfinite(p_loops).all().item())

        evo.train()
        opt = engine.build_optimizer(evo, 1e-2)
        opt.zero_grad(set_to_none=True)
        p_train, _ = evo.forward_sequence(x, edge_loops)  # type: ignore[operator]
        loss = (p_train ** 2).mean()
        loss.backward()
        init_grad = evo.recurrent.initial_weight.grad  # type: ignore[union-attr]
        evo_grad_ok = bool(
            init_grad is not None
            and torch.isfinite(init_grad).all().item()
            and float(init_grad.norm().item()) > 0.0
        )
        before_evo = {k: v.detach().clone() for k, v in evo.state_dict().items()}
        opt.step()
        evo_step_ok = any(not torch.equal(before_evo[k], v.detach()) for k, v in evo.state_dict().items())

        # 2. GRU & LSTM 探针
        rec_checks: Dict[str, bool] = {}
        for m_name in ("GRU", "LSTM"):
            net = engine.build_model(m_name, num_nodes=n, seed=0, device=device)
            rx = torch.ones((n, 6, 1), dtype=torch.float32, device=resolved) * 0.5
            net.eval()
            with torch.no_grad():
                ry1 = net(rx)
                ry2 = net(rx)
            net.train()
            ropt = engine.build_optimizer(net, 1e-3)
            ropt.zero_grad(set_to_none=True)
            rloss = (net(rx) ** 2).mean()
            rloss.backward()
            r_grad_ok = all(
                p.grad is not None and bool(torch.isfinite(p.grad).all().item())
                for p in net.parameters()
            )
            ropt.step()
            r_param_ok = all(bool(torch.isfinite(p).all().item()) for p in net.parameters())
            rec_checks[f"{m_name}_deterministic"] = bool(torch.equal(ry1, ry2))
            rec_checks[f"{m_name}_finite_grad_and_param"] = bool(
                r_grad_ok and r_param_ok and bool(torch.isfinite(ry1).all().item())
            )

        precision = {
            "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
            "num_threads": int(torch.get_num_threads()),
            "default_dtype": str(torch.get_default_dtype()),
            "matmul_allow_tf32": (
                bool(torch.backends.cuda.matmul.allow_tf32)
                if hasattr(torch.backends.cuda, "matmul")
                else None
            ),
            "cudnn_allow_tf32": (
                bool(torch.backends.cudnn.allow_tf32)
                if hasattr(torch.backends.cudnn, "allow_tf32")
                else None
            ),
            "amp_enabled": False,
        }
        checks = {
            "stable_topk_order": stable_topk_order_ok,
            "stable_topk_values": stable_topk_values_ok,
            "identity_convolution": identity_conv_ok,
            "evolvegcn_deterministic_repeat": evo_det_ok,
            "evolvegcn_finite_predictions": evo_finite_ok,
            "evolvegcn_initial_weight_grad": evo_grad_ok,
            "evolvegcn_update_changes_params": evo_step_ok,
            **rec_checks,
        }
        passed = all(bool(v) for v in checks.values())
        return {
            "status": "pass" if passed else "fail",
            "device": str(device),
            "checks": checks,
            "precision": precision,
            "elapsed_seconds": float(time.perf_counter() - started),
        }
    except Exception as exc:  # pragma: no cover - runtime dependent
        return {
            "status": "fail",
            "device": str(device),
            "checks": {},
            "precision": {},
            "elapsed_seconds": float(time.perf_counter() - started),
            "reason": f"{type(exc).__name__}: {exc}",
        }
