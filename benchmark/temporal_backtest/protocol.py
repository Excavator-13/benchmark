"""P2-t013-r0-backtest-L6-H3-v1 协议常量、配置契约、主切分拒止与原子写入原语。

设计边界：本模块严禁在顶层导入 ``torch``、``pandas``、``pyarrow`` 或 ``psutil``，
以确保纯 NumPy 脱机 ``recompute`` 可在最小科学计算环境中执行。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from benchmark.nograph_baseline import protocol as p01

SCIENTIFIC_VERSION = "P2-t013-r0-backtest-L6-H3-v1"
SCHEMA_VERSION = 1
CONFIG_SCHEMA_VERSION = 1
ARTIFACT_FORMAT_VERSION = 1
REPORT_VERSION = 1
REPORT_PROTOCOL = "T013-two-fold-backtest-report-v1"

PROTOCOL_REL = "research/phases/P02/t013-backtest-protocol.md"
PROTOCOL_PATH = p01.REPO_ROOT / PROTOCOL_REL

DATASET = "r0"
MODE = "count"
EXPECTED_R0_NODES = 2335
EVIDENCE_ROLE = "development_backtest"
EVAL_SPLIT_NAME = "eval"

FOLDS: Tuple[str, ...] = ("A", "B")
MODELS: Tuple[str, ...] = ("GRU", "LSTM", "EvolveGCNH")
MODEL_SEEDS: Tuple[int, ...] = (0, 1, 2)
REPEAT_ROLES: Tuple[str, ...] = ("a", "b")
PURPOSES: Tuple[str, ...] = ("formal", "fixture")
DEVICES: Tuple[str, ...] = ("cpu", "cuda")

#: 每模型冻结协议规格（禁止被配置覆盖）
MODEL_SPECS: Mapping[str, Mapping[str, Any]] = {
    "GRU": {
        "architecture": "GRU(1, 32) + Linear(32, 3)",
        "param_count": 3459,
        "hidden_size": 32,
        "layers": 1,
        "learning_rates": (1e-3, 3e-3),
        "epochs": 400,
        "tail_start": 320,
        "tail_end": 400,
        "diagnostic_epochs": (10, 50, 100, 200, 300, 320, 400),
    },
    "LSTM": {
        "architecture": "LSTM(1, 32, h_only) + Linear(32, 3)",
        "param_count": 4579,
        "hidden_size": 32,
        "layers": 1,
        "learning_rates": (1e-3, 3e-3),
        "epochs": 400,
        "tail_start": 320,
        "tail_end": 400,
        "diagnostic_epochs": (10, 50, 100, 200, 300, 320, 400),
    },
    "EvolveGCNH": {
        "architecture": "EvolveGCNH(self_only, k=6) + ReLU + Linear(6, 3)",
        "param_count": 315,
        "topk_k": 6,
        "min_nodes": 6,
        "learning_rates": (1e-3, 3e-3, 1e-2),
        "epochs": 500,
        "tail_start": 400,
        "tail_end": 500,
        "diagnostic_epochs": (10, 50, 100, 200, 300, 400, 500),
    },
}

# 44 条拟合矩阵固定计数
TOTAL_BLOCKS = 6
TOTAL_TRAJECTORIES = 44
SCREENING_COUNT = 14
CONFIRMATION_A_COUNT = 12
REPEAT_B_COUNT = 18
LOCKED_A_COUNT = 18
LOCKED_PAIR_COUNT = 18
SAMPLED_COUNT = 6

# 优化器与确定性控制
ADAM_BETAS: Tuple[float, float] = (0.9, 0.999)
ADAM_EPS = 1e-8
WEIGHT_DECAY = 0.0
AMSGRAD = False
GRAD_CLIP_NORM = 1.0
THREADS = 1
DEFAULT_NODE_CHUNK = 2048

# 采样与预算默认上限
FROZEN_SAMPLE_EPOCHS = 10
STEADY_EPOCHS_FORMAL: Tuple[int, ...] = (6, 7, 8, 9, 10)
FIXTURE_MIN_EPOCHS = 6
FIXTURE_MIN_SAMPLE_EPOCHS = 5
COST_FACTOR = 2.0
REPORT_RESERVE_FACTOR = 1.30
GIB = 1024**3
DEFAULT_BATCH_SECONDS = 8 * 3600.0
DEFAULT_FIT_SECONDS = 60 * 60.0
DEFAULT_SAMPLE_SECONDS = 15 * 60.0
DEFAULT_RAM_MIN_BYTES = 4 * GIB
DEFAULT_VRAM_MIN_BYTES = 2 * GIB
DEFAULT_DISK_MIN_BYTES = 4 * GIB

# 重复性、复算与非阻断学习诊断阈值
REPETITION_TOLERANCE_CPU = 1e-6
REPETITION_TOLERANCE_CUDA = 1e-4
RECOMPUTE_TOLERANCE = 1e-12
LEARNING_TRAIN_REDUCTION = 0.10
LEARNING_VAL_REDUCTION = 0.05
ZERO_MAE_IMPROVEMENT = 0.05
TAIL_RELATIVE = 0.01
TAIL_FLOOR = 1e-12
MIN_PASSING_SEEDS = 2
REQUIRED_SEED_COUNT = 3
RMSE_DEGRADATION_MAX = 0.01

# 不可触碰的历史主切分账本路径（物理禁止混用）
FORBIDDEN_HISTORICAL_LEDGERS: Tuple[Path, ...] = (
    p01.REPO_ROOT / "research" / "reports" / "p02-t006-execution-20261108-01" / "ledger.json",
    p01.REPO_ROOT / "research" / "reports" / "p02-t008-execution-20261210-01" / "ledger.json",
    p01.REPO_ROOT / "research" / "reports" / "p02-t008-evolvegcn-h-execution-20261211-01" / "ledger.json",
)
FORBIDDEN_HISTORICAL_BATCH_IDS: Tuple[str, ...] = (
    "p02-t006-effective-20261108-01",
    "p02-t008-lstm-v6-20261210-01",
    "p02-t008-evolvegcn-h-v1-20261211-01",
)

# 已知主切分历史科学版本（必须拒绝作为 T013 依据或断点父目录）
MAIN_SPLIT_SCIENTIFIC_VERSIONS: Tuple[str, ...] = (
    "P2-effective-training-L6-H3-v1",
    "P2-effective-training-L6-H3-v2",
    "P2-effective-training-L6-H3-v3",
    "P2-effective-training-L6-H3-v4-region",
    "P2-effective-training-L6-H3-v5-parametric-gru",
    "P2-effective-training-L6-H3-v6-t008-lstm",
    "P2-t008-evolvegcn-h-L6-H3-v1",
    "P2-EvolveGCNH-ablation-L6-H3-v1",
    "P2-EvolveGCNH-ablation-L6-H3-v2",
    "P1-count-L6-H3-v3",
)

# P01-T007 已公开 r0 两折身份与数值（源自 t013-backtest-protocol.md §1.3 与 p01-t007-backtest-20261017-01/report.md）
P01_T007_R0_REFERENCE: Mapping[str, Any] = {
    "dataset": "r0",
    "mode": "count",
    "nodes": 2335,
    "source_sha256": "fc8ebd497f3100f76bc92078529535055a34c281857d61a8d7bd8034898c6946",
    "node_keys_sha256": "8928c4f21d4585d4dc79811e72d0c733649fa525ef900fb8db25328d7f9cb6fa",
    "folds": {
        "A": {
            "p01_run_id": "p01-r0-backtest-a-001",
            "naive_ref": "LastValue",
            "selected_lambda": 0.1,
            "validation_MSE": {
                "LastValue": (334910.23, 0.05),
                "SharedRidge": (414543.28, 0.05),
            },
            "eval_MAE": {
                "Zero": (842.201, 0.005),
                "LastValue": (161.203, 0.005),
                "WindowMean6": (201.259, 0.005),
                "TrainMean18": (175.527, 0.005),
                "SeasonalNaive12": (211.845, 0.005),
                "SharedRidge": (193.080, 0.005),
            },
            "eval_RMSE": {
                "LastValue": (674.846, 0.005),
                "SharedRidge": (674.213, 0.005),
            },
        },
        "B": {
            "p01_run_id": "p01-r0-backtest-b-001",
            "naive_ref": "TrainMean21",
            "selected_lambda": 1.0,
            "validation_MSE": {
                "TrainMean21": (393486.41, 0.05),
                "SharedRidge": (465247.78, 0.05),
            },
            "eval_MAE": {
                "Zero": (910.068, 0.005),
                "LastValue": (358.163, 0.005),
                "WindowMean6": (283.297, 0.005),
                "TrainMean21": (297.182, 0.005),
                "SeasonalNaive12": (202.401, 0.005),
                "SharedRidge": (287.722, 0.005),
            },
            "eval_RMSE": {
                "TrainMean21": (1193.633, 0.005),
                "SharedRidge": (1139.489, 0.005),
            },
        },
    },
}

# 主切分历史对照摘要（仅作开发报告并列参照，不重跑主切分、不使用 'test' 作评估 split 键）
MAIN_SPLIT_HISTORICAL_REFERENCE: Mapping[str, Mapping[str, Any]] = {
    "GRU": {
        "source_report": "research/reports/p02-t006-v3-r0-gru-20261129-01/report.md",
        "selected_learning_rate": 1e-3,
        "seed0_best_epoch": 240,
        "seed0_validation_MSE": 193911.81,
        "seed0_validation_MAE": 110.153,
        "historical_main_four_window_MAE": 181.9078,
        "historical_main_four_window_RMSE": 989.5161,
        "reference_only": True,
    },
    "LSTM": {
        "source_report": "research/reports/p02-t008-r0-lstm-v6-cuda-20261211-01/report.md",
        "selected_learning_rate": 1e-3,
        "seed0_best_epoch": 271,
        "seed0_validation_MSE": 169870.6483,
        "seed0_validation_MAE": 113.5050,
        "historical_main_four_window_MAE": 183.6482,
        "historical_main_four_window_RMSE": 957.0214,
        "reference_only": True,
    },
    "EvolveGCNH": {
        "source_report": "research/runs/p02-t012-r0-20261216T234336Z/summary.md",
        "branch": "A_self_only",
        "selected_learning_rate": 3e-3,
        "seed0_validation_MAE": None,
        "seed0_historical_main_four_window_MAE": 198.00864132159614,
        "seed0_historical_main_four_window_RMSE": 989.8199706401437,
        "reference_only": True,
    },
}

DELIVERY_FILES: Mapping[str, str] = {
    "config": "config.json",
    "plan": "plan.json",
    "preflight": "preflight.json",
    "ledger": "ledger.json",
    "limits_history": "limits-history.json",
    "cost_sample": "cost-sample.json",
    "pair_gate": "pair-gate.json",
    "selection": "selection.json",
    "lock": "lock.json",
    "commands": "commands.jsonl",
    "report": "report/report.json",
    "report_arrays": "report/arrays.npz",
    "report_provenance": "report/provenance.json",
    "report_summary": "report/summary.md",
    "report_manifest": "report/artifacts-sha256.json",
    "recompute": "report/recompute.json",
}

TRAJECTORY_FILES: Mapping[str, str] = {
    "config": "config.json",
    "matrix": "matrix.json",
    "identity": "identity.json",
    "init_digest": "init-digest.json",
    "history": "history.json",
    "gradients": "gradients.json",
    "scores": "scores.json",
    "metrics": "metrics.json",
    "fit_diagnostics": "fit-diagnostics.json",
    "preprocessing": "preprocessing.json",
    "baselines": "baselines.json",
    "status": "status.json",
    "billing": "billing.json",
    "timing": "epoch-timing.json",
    "best_weights": "weights/best.pt",
    "last_recovery": "recovery/last.pt",
    "arrays": "arrays.npz",
}


class T013Error(ValueError):
    """协议、配置、隔离或篡改违规错误（CLI 退出码 2）。"""


class T013Paused(RuntimeError):
    """因单 worker 锁、资源停止线或预算限制暂停（CLI 退出码 4）。"""

    def __init__(self, reason: str, detail: Optional[Mapping[str, Any]] = None):
        super().__init__(reason)
        self.reason = str(reason)
        self.detail = dict(detail or {})

    def payload(self) -> Dict[str, Any]:
        return {"paused": True, "reason": self.reason, "detail": self.detail}


class T013Blocked(T013Paused):
    """门控（预检/成本/锁定/重复性）未通过阻断（CLI 退出码 4）。"""


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def iso_now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(Path(path), "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def protocol_document_sha256(path: Path) -> str:
    """跨 LF/CRLF 统一规范化计算协议文档 SHA-256。"""
    digest = hashlib.sha256()
    with open(Path(path), "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block.replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def canonical_json(payload: Any) -> str:
    return json.dumps(safe_json(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def content_sha256(payload: Any) -> str:
    return sha256_bytes(canonical_json(payload).encode("utf-8"))


def safe_json(value: Any) -> Any:
    """将常见 NumPy 标量/数组及 Path 转换为严格 JSON 兼容类型。"""
    if isinstance(value, Mapping):
        return {str(k): safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_json(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    # 使用模块名/属性判定避免顶层导入 numpy
    type_mod = type(value).__module__
    if type_mod.startswith("numpy"):
        if hasattr(value, "tolist"):
            return safe_json(value.tolist())
        if hasattr(value, "item"):
            return safe_json(value.item())
    return value


def write_bytes_atomic(path: Path, data: bytes) -> Path:
    """同目录临时文件 + fsync + os.replace 原子写（含 Windows WinError 5 重试）。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.{os.getpid()}.", suffix=".tmp", dir=str(target.parent)
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        retries = 0
        while True:
            try:
                os.replace(tmp_name, target)
                break
            except PermissionError as exc:
                winerr = getattr(exc, "winerror", None)
                if sys.platform != "win32" or winerr not in (5, 32, 33) or retries >= 7:
                    raise
                time.sleep(min(0.02 * (2**retries), 0.25))
                retries += 1
    except BaseException:
        try:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


def write_text_atomic(path: Path, text: str) -> Path:
    return write_bytes_atomic(path, text.encode("utf-8"))


def write_json_atomic(path: Path, payload: Any) -> Path:
    text = json.dumps(safe_json(payload), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    return write_text_atomic(path, text)


def protocol_identity_payload() -> Dict[str, Any]:
    if not PROTOCOL_PATH.is_file():
        raise T013Error(f"missing T013 protocol document: {PROTOCOL_PATH}")
    return {
        "scientific_version": SCIENTIFIC_VERSION,
        "documents": [
            {
                "path": PROTOCOL_REL,
                "sha256": protocol_document_sha256(PROTOCOL_PATH),
            }
        ],
    }


def protocol_identity_sha256() -> str:
    return content_sha256(protocol_identity_payload())


def validate_fold(fold: Any) -> str:
    if fold not in FOLDS:
        raise T013Error(f"fold must be one of {list(FOLDS)}, got {fold!r}")
    return str(fold)


def validate_model(model: Any) -> str:
    if model not in MODELS:
        raise T013Error(f"model must be one of {list(MODELS)}, got {model!r}")
    return str(model)


def validate_purpose(purpose: Any) -> str:
    if purpose not in PURPOSES:
        raise T013Error(f"purpose must be one of {list(PURPOSES)}, got {purpose!r}")
    return str(purpose)


def validate_device(device: Any) -> str:
    if device not in DEVICES:
        raise T013Error(f"device must be one of {list(DEVICES)}, got {device!r}")
    return str(device)


def repetition_tolerance_for_device(device: str) -> float:
    validate_device(device)
    return REPETITION_TOLERANCE_CUDA if device == "cuda" else REPETITION_TOLERANCE_CPU


def _is_within(child: Path, parent: Path) -> bool:
    try:
        resolved_child = Path(os.path.realpath(str(Path(child).expanduser())))
        resolved_parent = Path(os.path.realpath(str(Path(parent).expanduser())))
        return resolved_child == resolved_parent or resolved_parent in resolved_child.parents
    except OSError:
        return False


def validate_output_root(root: Path, purpose: str, *, repo: Optional[Path] = None) -> Path:
    """强制分离 formal（research/runs/）与 fixture（禁止落入正式目录）输出根目录。"""
    validate_purpose(purpose)
    base = Path(repo or p01.REPO_ROOT)
    resolved = Path(os.path.realpath(str(Path(root).expanduser())))
    formal_runs = base / "research" / "runs"
    if purpose == "formal":
        if not _is_within(resolved, formal_runs) or resolved == Path(os.path.realpath(str(formal_runs))):
            raise T013Error(
                f"formal T013 output_root must be a dedicated directory inside {formal_runs}: {root}"
            )
    else:
        forbidden = (
            base / "research",
            base / "experiments_archive",
            base / "dataset",
            base / "benchmark",
        )
        for protected in forbidden:
            if _is_within(resolved, protected):
                raise T013Error(
                    f"fixture T013 output_root {root} must not reside inside formal directory {protected}"
                )
    return resolved


def reject_main_split_artifact(
    artifact: Any,
    *,
    label: str = "artifact",
    repo: Optional[Path] = None,
) -> None:
    """拒绝任何主切分（T006/T007/T008/T012）产物、配置、账本或 checkpoint。"""
    base = Path(repo or p01.REPO_ROOT)
    if isinstance(artifact, (str, Path)):
        candidate = Path(artifact)
        resolved = Path(os.path.realpath(str(candidate.expanduser())))
        for forbidden_ledger in FORBIDDEN_HISTORICAL_LEDGERS:
            if resolved == Path(os.path.realpath(str(forbidden_ledger))):
                raise T013Error(f"{label}: forbidden historical ledger path {candidate}")
        # 检查已知历史 run 命名特征
        lowered = str(candidate).lower()
        for prefix in ("p02-t006", "p02-t007", "p02-t008", "p02-t012", "p01-"):
            if prefix in lowered:
                raise T013Error(
                    f"{label}: main-split/historical path {candidate} cannot be used as T013 evidence or parent"
                )
        if candidate.is_file() and candidate.suffix == ".json":
            try:
                payload = json.loads(candidate.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise T013Error(f"{label}: unreadable JSON {candidate}: {exc}") from exc
            reject_main_split_artifact(payload, label=f"{label} ({candidate})", repo=base)
            return
        if candidate.is_dir():
            for probe_name in ("config.json", "provenance.json", "selection.json", "status.json", "ledger.json", "matrix.json"):
                probe = candidate / probe_name
                if probe.is_file():
                    reject_main_split_artifact(probe, label=f"{label}/{probe_name}", repo=base)
            return
        return

    if isinstance(artifact, Mapping):
        sci = artifact.get("scientific_version")
        if sci is not None and sci != SCIENTIFIC_VERSION:
            if sci in MAIN_SPLIT_SCIENTIFIC_VERSIONS or str(sci).startswith(("P1-", "P2-effective-", "P2-t008-", "P2-EvolveGCNH-")):
                raise T013Error(
                    f"{label}: rejects main-split scientific_version {sci!r}; requires {SCIENTIFIC_VERSION!r}"
                )
            raise T013Error(
                f"{label}: incompatible scientific_version {sci!r}; requires {SCIENTIFIC_VERSION!r}"
            )
        batch_id = artifact.get("batch_id")
        if batch_id in FORBIDDEN_HISTORICAL_BATCH_IDS:
            raise T013Error(f"{label}: forbidden historical batch_id {batch_id!r}")
        for key in ("evaluation_split", "split", "run_type"):
            val = artifact.get(key)
            if val == "test" or (isinstance(val, str) and any(tag in val for tag in ("t006", "t008", "t012", "effective"))):
                raise T013Error(f"{label}: contains main-split marker {key}={val!r}")
        if "test_starts" in artifact and artifact.get("test_starts"):
            raise T013Error(f"{label}: contains main-split test_starts={artifact.get('test_starts')!r}")
        if "train_starts" in artifact and isinstance(artifact["train_starts"], list):
            if len(artifact["train_starts"]) == 19:
                raise T013Error(f"{label}: 19-window train_starts belongs to main split, not Fold A (10) / Fold B (13)")
        # 递归检查嵌套配置与科学身份
        for nested in ("config", "scientific_identity", "identity", "provenance", "plan"):
            if isinstance(artifact.get(nested), Mapping):
                reject_main_split_artifact(artifact[nested], label=f"{label}.{nested}", repo=base)


@dataclass(frozen=True)
class Limits:
    """T013 批次成本与宿主机资源阈值。"""

    time_seconds: float = DEFAULT_FIT_SECONDS
    sample_seconds: float = DEFAULT_SAMPLE_SECONDS
    spend_seconds: float = DEFAULT_BATCH_SECONDS
    ram_bytes: int = DEFAULT_RAM_MIN_BYTES
    vram_bytes: int = DEFAULT_VRAM_MIN_BYTES
    disk_bytes: int = DEFAULT_DISK_MIN_BYTES

    LIMIT_FIELDS: Tuple[str, ...] = (
        "time_seconds",
        "sample_seconds",
        "spend_seconds",
        "ram_bytes",
        "vram_bytes",
        "disk_bytes",
    )

    def validate(self) -> "Limits":
        for name in ("time_seconds", "sample_seconds", "spend_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise T013Error(f"limits.{name} must be numeric, got {value!r}")
            if not math.isfinite(float(value)) or float(value) <= 0.0:
                raise T013Error(f"limits.{name} must be finite and > 0, got {value!r}")
        for name in ("ram_bytes", "vram_bytes", "disk_bytes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise T013Error(f"limits.{name} must be an integer byte count, got {value!r}")
            if value < 0:
                raise T013Error(f"limits.{name} must be >= 0, got {value!r}")
        return self

    def payload(self) -> Dict[str, Any]:
        return {name: getattr(self, name) for name in self.LIMIT_FIELDS}

    @classmethod
    def from_payload(cls, payload: Any) -> "Limits":
        if payload is None:
            return cls().validate()
        if not isinstance(payload, Mapping):
            raise T013Error("limits must be a JSON object")
        unknown = sorted(set(payload) - set(cls.LIMIT_FIELDS))
        if unknown:
            raise T013Error(f"unknown limits field(s): {unknown}")
        return cls(
            time_seconds=float(payload.get("time_seconds", DEFAULT_FIT_SECONDS)),
            sample_seconds=float(payload.get("sample_seconds", DEFAULT_SAMPLE_SECONDS)),
            spend_seconds=float(payload.get("spend_seconds", DEFAULT_BATCH_SECONDS)),
            ram_bytes=int(payload.get("ram_bytes", DEFAULT_RAM_MIN_BYTES)),
            vram_bytes=int(payload.get("vram_bytes", DEFAULT_VRAM_MIN_BYTES)),
            disk_bytes=int(payload.get("disk_bytes", DEFAULT_DISK_MIN_BYTES)),
        ).validate()


CONFIG_FIELDS: Tuple[str, ...] = (
    "schema_version",
    "scientific_version",
    "purpose",
    "device",
    "output_root",
    "demand_path",
    "limits",
    "epochs_recurrent",
    "epochs_evolvegcn",
    "sample_epochs",
    "node_chunk",
    "published_inputs",
    "p01_reference_check",
)

FORBIDDEN_CONFIG_OVERRIDE_FIELDS: Tuple[str, ...] = (
    "learning_rate",
    "learning_rates",
    "seeds",
    "model_seeds",
    "folds",
    "models",
    "matrix",
    "tail_start_epoch",
    "tail_end_epoch",
    "grad_clip",
    "adam_betas",
    "weight_decay",
    "main_split_selection",
    "parent_checkpoint",
    "resume_from_main",
    "t006_dir",
    "t008_dir",
    "t012_dir",
)


@dataclass(frozen=True)
class BacktestConfig:
    """T013 不可变执行配置。"""

    schema_version: int
    scientific_version: str
    purpose: str
    device: str
    output_root: str
    demand_path: Optional[str]
    limits: Limits
    epochs_recurrent: int
    epochs_evolvegcn: int
    sample_epochs: int
    node_chunk: int = DEFAULT_NODE_CHUNK
    published_inputs: bool = True
    p01_reference_check: bool = True
    source_config_path: Optional[str] = None

    @property
    def output_dir(self) -> Path:
        return Path(self.output_root)

    @property
    def ledger_path(self) -> Path:
        return self.output_dir / DELIVERY_FILES["ledger"]

    @property
    def steady_epochs(self) -> Tuple[int, ...]:
        start = max(1, int(self.sample_epochs) - 4)
        return tuple(range(start, int(self.sample_epochs) + 1))

    def epochs_for_model(self, model: str) -> int:
        validate_model(model)
        return int(self.epochs_evolvegcn) if model == "EvolveGCNH" else int(self.epochs_recurrent)

    def tail_bounds_for_model(self, model: str) -> Tuple[int, int]:
        total = self.epochs_for_model(model)
        if self.purpose == "formal":
            spec = MODEL_SPECS[model]
            return int(spec["tail_start"]), int(spec["tail_end"])
        start = max(1, int(math.floor(0.8 * total)))
        return start, total

    def diagnostic_epochs_for_model(self, model: str) -> Tuple[int, ...]:
        total = self.epochs_for_model(model)
        if self.purpose == "formal":
            return tuple(int(v) for v in MODEL_SPECS[model]["diagnostic_epochs"])
        t_start, t_end = self.tail_bounds_for_model(model)
        vals = {int(self.sample_epochs), t_start, t_end}
        return tuple(sorted(v for v in vals if 1 <= v <= total))

    def resolve_demand_path(self) -> Path:
        if self.demand_path:
            return Path(self.demand_path)
        return p01.demand_path(DATASET)

    def snapshot(self) -> Dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "scientific_version": self.scientific_version,
            "dataset": DATASET,
            "mode": MODE,
            "evidence_role": EVIDENCE_ROLE,
            "purpose": self.purpose,
            "device": self.device,
            "output_root": self.output_root,
            "demand_path": self.demand_path,
            "limits": self.limits.payload(),
            "epochs_recurrent": int(self.epochs_recurrent),
            "epochs_evolvegcn": int(self.epochs_evolvegcn),
            "sample_epochs": int(self.sample_epochs),
            "node_chunk": int(self.node_chunk),
            "published_inputs": bool(self.published_inputs),
            "p01_reference_check": bool(self.p01_reference_check),
        }

    def science_snapshot(self) -> Dict[str, Any]:
        """路径无关的科学配置快照（用于恢复与复算校验）。"""
        return {
            "scientific_version": self.scientific_version,
            "dataset": DATASET,
            "mode": MODE,
            "purpose": self.purpose,
            "device": self.device,
            "epochs_recurrent": int(self.epochs_recurrent),
            "epochs_evolvegcn": int(self.epochs_evolvegcn),
            "sample_epochs": int(self.sample_epochs),
            "node_chunk": int(self.node_chunk),
            "published_inputs": bool(self.published_inputs),
        }

    def validate(self, *, repo: Optional[Path] = None) -> "BacktestConfig":
        if self.schema_version != CONFIG_SCHEMA_VERSION:
            raise T013Error(f"unsupported schema_version {self.schema_version!r}")
        if self.scientific_version != SCIENTIFIC_VERSION:
            raise T013Error(
                f"scientific_version must be {SCIENTIFIC_VERSION!r}, got {self.scientific_version!r}"
            )
        validate_purpose(self.purpose)
        validate_device(self.device)
        validate_output_root(self.output_dir, self.purpose, repo=repo)
        self.limits.validate()
        if isinstance(self.node_chunk, bool) or not isinstance(self.node_chunk, int) or self.node_chunk <= 0:
            raise T013Error(f"node_chunk must be a positive integer, got {self.node_chunk!r}")
        if self.purpose == "formal":
            if not self.published_inputs:
                raise T013Error("formal T013 requires published_inputs=true")
            if not self.p01_reference_check:
                raise T013Error("formal T013 requires p01_reference_check=true")
            if self.epochs_recurrent != int(MODEL_SPECS["GRU"]["epochs"]):
                raise T013Error("formal T013 freezes GRU/LSTM epochs at 400")
            if self.epochs_evolvegcn != int(MODEL_SPECS["EvolveGCNH"]["epochs"]):
                raise T013Error("formal T013 freezes EvolveGCNH epochs at 500")
            if self.sample_epochs != FROZEN_SAMPLE_EPOCHS:
                raise T013Error("formal T013 freezes sample_epochs at 10")
        else:
            if self.published_inputs:
                raise T013Error("fixture execution cannot claim published_inputs=true")
            min_ep = min(self.epochs_recurrent, self.epochs_evolvegcn)
            if self.epochs_recurrent < FIXTURE_MIN_EPOCHS or self.epochs_recurrent > 400:
                raise T013Error(f"fixture epochs_recurrent must be in [6, 400], got {self.epochs_recurrent}")
            if self.epochs_evolvegcn < FIXTURE_MIN_EPOCHS or self.epochs_evolvegcn > 500:
                raise T013Error(f"fixture epochs_evolvegcn must be in [6, 500], got {self.epochs_evolvegcn}")
            if self.sample_epochs < FIXTURE_MIN_SAMPLE_EPOCHS or self.sample_epochs > min_ep:
                raise T013Error(
                    f"fixture sample_epochs must be in [{FIXTURE_MIN_SAMPLE_EPOCHS}, {min_ep}], "
                    f"got {self.sample_epochs}"
                )
        return self

    @classmethod
    def from_payload(
        cls,
        payload: Mapping[str, Any],
        *,
        base_dir: Optional[Path] = None,
        repo: Optional[Path] = None,
    ) -> "BacktestConfig":
        reject_main_split_artifact(payload, label="config", repo=repo)
        if not isinstance(payload, Mapping):
            raise T013Error("T013 configuration must be a JSON object")
        frozen = [name for name in FORBIDDEN_CONFIG_OVERRIDE_FIELDS if name in payload]
        if frozen:
            raise T013Error(f"configuration attempts to override frozen T013 condition(s): {frozen}")
        unknown = sorted(set(payload) - set(CONFIG_FIELDS))
        if unknown:
            raise T013Error(f"unknown T013 configuration field(s): {unknown}")
        required = ("schema_version", "scientific_version", "purpose", "device", "output_root")
        missing = [name for name in required if name not in payload]
        if missing:
            raise T013Error(f"T013 configuration is missing required field(s): {missing}")
        if isinstance(payload["schema_version"], bool) or payload["schema_version"] != CONFIG_SCHEMA_VERSION:
            raise T013Error(f"unsupported schema_version {payload['schema_version']!r}")
        purpose = validate_purpose(payload["purpose"])
        device = validate_device(payload["device"])
        raw_root = payload["output_root"]
        if not isinstance(raw_root, str) or not raw_root.strip():
            raise T013Error("output_root must be a nonempty path string")
        root_path = Path(raw_root).expanduser()
        if not root_path.is_absolute():
            root_path = (base_dir or Path.cwd()) / root_path
        root_path = Path(os.path.realpath(str(root_path)))

        raw_demand = payload.get("demand_path")
        demand_path: Optional[str] = None
        if raw_demand is not None:
            if not isinstance(raw_demand, str) or not raw_demand.strip():
                raise T013Error("demand_path must be a nonempty path string or null")
            dp = Path(raw_demand).expanduser()
            if not dp.is_absolute():
                dp = (base_dir or Path.cwd()) / dp
            demand_path = str(Path(os.path.realpath(str(dp))))

        if purpose == "formal":
            ep_rec = payload.get("epochs_recurrent", 400)
            ep_evo = payload.get("epochs_evolvegcn", 500)
            ep_smp = payload.get("sample_epochs", FROZEN_SAMPLE_EPOCHS)
        else:
            ep_rec = payload.get("epochs_recurrent", 8)
            ep_evo = payload.get("epochs_evolvegcn", 8)
            ep_smp = payload.get("sample_epochs", min(FROZEN_SAMPLE_EPOCHS, max(FIXTURE_MIN_SAMPLE_EPOCHS, int(min(ep_rec, ep_evo)) - 1)))

        for field_name, val in (
            ("epochs_recurrent", ep_rec),
            ("epochs_evolvegcn", ep_evo),
            ("sample_epochs", ep_smp),
        ):
            if isinstance(val, bool) or not isinstance(val, int):
                raise T013Error(f"{field_name} must be an integer, got {val!r}")

        node_chunk = payload.get("node_chunk", DEFAULT_NODE_CHUNK)
        published = payload.get("published_inputs", purpose == "formal")
        p01_check = payload.get("p01_reference_check", purpose == "formal")
        if not isinstance(published, bool) or not isinstance(p01_check, bool):
            raise T013Error("published_inputs and p01_reference_check must be booleans")

        limits = Limits.from_payload(payload.get("limits"))
        return cls(
            schema_version=CONFIG_SCHEMA_VERSION,
            scientific_version=str(payload["scientific_version"]),
            purpose=purpose,
            device=device,
            output_root=str(root_path),
            demand_path=demand_path,
            limits=limits,
            epochs_recurrent=int(ep_rec),
            epochs_evolvegcn=int(ep_evo),
            sample_epochs=int(ep_smp),
            node_chunk=int(node_chunk),
            published_inputs=bool(published),
            p01_reference_check=bool(p01_check),
        ).validate(repo=repo)

    @classmethod
    def load(cls, path: Path, *, repo: Optional[Path] = None) -> "BacktestConfig":
        target = Path(path)
        if not target.is_file():
            raise T013Error(f"T013 configuration file is missing: {target}")
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise T013Error(f"{target}: configuration is not valid JSON: {exc}") from exc
        cfg = cls.from_payload(payload, base_dir=target.resolve().parent, repo=repo)
        return cls(**{**cfg.__dict__, "source_config_path": str(target.resolve())})
