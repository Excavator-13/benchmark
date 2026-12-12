"""P2-t008-evolvegcn-h-L6-H3-v1 协议常量、绑定校验与配置契约。

本模块不导入 torch、pandas、PyG 或 psutil，确保 saved-only 检查可在纯 NumPy
环境下运行。
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from benchmark.nograph_baseline import protocol as p01

SCIENTIFIC_VERSION = "P2-t008-evolvegcn-h-L6-H3-v1"
ARTIFACT_FORMAT_VERSION = 2
REPORT_VERSION = 1

P02_T008_EVOLVEGCNH_PROTOCOL_REL = "research/phases/P02/protocol-t008-evolvegcn-h.md"
P02_T008_EVOLVEGCNH_PROTOCOL_PATH = (
    p01.REPO_ROOT / "research" / "phases" / "P02" / "protocol-t008-evolvegcn-h.md"
)
P02_T008_EVOLVEGCNH_BINDING_PATH = P02_T008_EVOLVEGCNH_PROTOCOL_PATH.with_suffix(".binding.json")
DEFAULT_PROTOCOL_DOCUMENTS: Tuple[Tuple[str, Path], ...] = (
    (P02_T008_EVOLVEGCNH_PROTOCOL_REL, P02_T008_EVOLVEGCNH_PROTOCOL_PATH),
)

DATASETS: Tuple[str, ...] = ("r0", "region", "r1")
MODES: Tuple[str, ...] = ("count",)
MODELS: Tuple[str, ...] = ("EvolveGCNH",)
GRAPH_MODES: Tuple[str, ...] = ("real", "no_edge", "shuffled")
SHUFFLE_SEEDS: Tuple[int, ...] = (0, 1, 2)
SEEDS: Tuple[int, ...] = (0, 1, 2)
LR_CANDIDATES: Tuple[float, ...] = (1e-3, 3e-3, 1e-2)
REPEAT_ROLES: Tuple[str, ...] = ("a", "b")
CANDIDATE_ROLES: Tuple[str, ...] = ("screening", "confirmation")
PURPOSES: Tuple[str, ...] = ("formal", "development")

OPERATIONS: Tuple[str, ...] = (
    "preflight",
    "fit",
    "resume",
    "select",
    "stage",
    "diagnose",
    "report",
    "recompute",
    "compare",
    "summarize-shuffled",
    "budget-debit",
)

# -- 模型、切分与优化参数 ----------------------------------------------------
WINDOW_SIZE = p01.INPUT_LENGTH  # 6
HORIZON = p01.HORIZON  # 3
TRAIN_MONTHS = p01.TRAIN_OBSERVATION_MONTH_COUNT  # 27
TRAIN_WINDOW_COUNT = len(p01.MAIN_SPLIT.train_starts)  # 19
UPDATES_PER_EPOCH = 1  # EvolveGCN-H 每轮跨 19 个时间快照顺序递归后更新 1 次
DEFAULT_EPOCHS = 500
MIN_TARGET_EPOCHS = 500
MAX_TARGET_EPOCHS = 1200
DEFAULT_DIAGNOSTIC_EPOCHS: Tuple[int, ...] = (10, 50, 100, 200, 300, 400, 500)
PARAMETER_COUNT_EVOLVEGCNH = 315
MIN_NODES_EVOLVEGCNH = 6

ADAM_BETAS: Tuple[float, float] = (0.9, 0.999)
ADAM_EPS = 1e-8
WEIGHT_DECAY = 0.0
AMSGRAD = False
GRAD_CLIP_NORM = 1.0

# -- 有效性、末段、重复与对照触发阈值 ----------------------------------------
LEARNING_TRAIN_REDUCTION = 0.10
LEARNING_VAL_REDUCTION = 0.05
ZERO_MAE_IMPROVEMENT = 0.05
BUDGET_TAIL_RELATIVE = 0.01
BUDGET_TAIL_FLOOR = 1e-12
MIN_PASSING_SEEDS = 2
REQUIRED_SEED_COUNT = 3
REPETITION_TOLERANCE = 1e-6
RECOMPUTE_TOLERANCE = 1e-12
CONTROL_TRIGGER_GAP_THRESHOLD = 0.05

# -- 成本与资源停止线（对齐冻结绑定） -----------------------------------------
GIB = 1024**3
MEMORY_STOP_BYTES = 8 * GIB  # 8589934592
AVAILABLE_MEMORY_MIN_BYTES = 6 * GIB  # 6442450944
DISK_FREE_MIN_BYTES = 5 * GIB  # 5368709120
MONITOR_INTERVAL_SECONDS = 5.0
COST_SAMPLE_EPOCHS = 10
COST_SAMPLE_SECONDS = 15 * 60  # 900
FIT_SECONDS = 60 * 60  # 3600
BATCH_SECONDS = 12 * 60 * 60  # 43200
STEADY_STATE_EPOCHS: Tuple[int, ...] = (6, 7, 8, 9, 10)
COST_RESERVE_FACTOR = 1.3
COST_RESERVE_NOTE = "1.3 * (setup + 2 * epochs * t) with t median of epochs 6..10"
MAX_FITS_PER_BLOCK = 9  # 最多 3 screening + 2 a + 3 b = 8 (留余量至 9)

# -- 图打乱契约 (dds-v2) -----------------------------------------------------
SHUFFLE_ALGORITHM = "context-local-directed-double-edge-swap"
SHUFFLE_VERSION = "dds-v2"
SHUFFLE_ACCEPT_FACTOR = 10
SHUFFLE_ATTEMPT_LIMIT_FACTOR = 500
SHUFFLE_PROPOSAL_BATCH = 4096

# -- 三粒度发布数据与发布图断言 -----------------------------------------------
PUBLISHED_CONTEXT_STRIDE = 2335
PUBLISHED_DEMAND: Mapping[str, Mapping[str, Any]] = {
    "r0": {"nodes": 2335, "contexts": (0,), "skills": (0, 2334), "months": 36},
    "region": {"nodes": 16345, "contexts": tuple(range(7)), "skills": (0, 2334), "months": 36},
    "r1": {"nodes": 32690, "contexts": tuple(range(14)), "skills": (0, 2334), "months": 36},
}
PUBLISHED_GRAPH: Mapping[str, Mapping[str, int]] = {
    "r0": {"unique_edges": 60804, "covered_nodes": 314},
    "region": {"unique_edges": 218840, "covered_nodes": 2185},
    "r1": {"unique_edges": 200736, "covered_nodes": 3756},
}

# -- 运行目录标准文件 --------------------------------------------------------
RUN_DIRECTORY_FILES: Mapping[str, str] = {
    "config": "config.json",
    "command": "command.json",
    "provenance": "provenance.json",
    "status": "status.json",
    "readable_report": "report.json",
    "summary": "summary.md",
    "preprocessing": "preprocessing.json",
    "keys": "keys.npy",
    "months": "months.json",
    "splits": "splits.json",
    "history": "history.json",
    "scores": "scores.json",
    "gradients": "gradients.json",
    "baselines": "baselines.json",
    "fit_diagnostics": "fit-diagnostics.json",
    "masks": "masks.npz",
    "graph_edges": "graph/edges.npy",
    "graph_audit": "graph/audit.json",
    "source_edges": "graph/source_edges.npy",
    "exec_edges": "graph/exec_edges.npy",
    "coverage_mask": "graph/has_nonself_neighbor.npy",
    "validation_prediction": "validation/prediction.npy",
    "validation_gold": "validation/gold.npy",
    "validation_metrics": "validation/metrics.json",
    "test_prediction": "test/prediction.npy",
    "test_gold": "test/gold.npy",
    "test_last_value": "test/last_value.npy",
    "test_shared_ridge": "test/shared_ridge.npy",
    "test_windows": "test/windows.json",
    "metrics": "metrics.json",
    "best_weights": "weights/best.pt",
    "last_recovery": "recovery/last.pt",
    "cost": "cost.json",
    "ledger": "ledger.json",
    "selection": "selection.json",
    "diagnostics": "diagnostics.json",
}

RECOMPUTE_ARRAYS: Tuple[str, ...] = (
    "test/prediction.npy",
    "test/gold.npy",
    "test/last_value.npy",
    "test/shared_ridge.npy",
    "validation/prediction.npy",
    "validation/gold.npy",
    "keys.npy",
    "masks.npz",
    "graph/edges.npy",
)

HASH_ALGORITHM = "sha256"
SOURCE_EDGES_FILE = "graph/source_edges.npy"
EXEC_EDGES_FILE = "graph/exec_edges.npy"
COVERAGE_MASK_FILE = "graph/has_nonself_neighbor.npy"
GRAPH_IDENTITY_FILE = "graph/audit.json"


class ProtocolError(ValueError):
    """请求或保存证据违反 P2-t008-evolvegcn-h-L6-H3-v1 协议时抛出。"""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    from . import resources

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            resources.check_stage_budget()
            digest.update(block)
    return digest.hexdigest()


def protocol_document_sha256(path: Path) -> str:
    """对协议文档执行跨平台 CRLF->LF 归一化并计算 SHA256。"""
    from . import resources

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            resources.check_stage_budget()
            digest.update(block.replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def content_sha256(payload: Any) -> str:
    return sha256_bytes(canonical_json(payload).encode("utf-8"))


def resolve_document(relative_or_absolute: str, *, base: Optional[Path] = None) -> Path:
    path = Path(relative_or_absolute)
    if path.is_absolute():
        return path
    root = Path(base) if base is not None else p01.REPO_ROOT
    return root / path


def protocol_document_identities(
    *,
    documents: Optional[Sequence[Tuple[str, Path]]] = None,
) -> List[Dict[str, str]]:
    selected = list(documents if documents is not None else DEFAULT_PROTOCOL_DOCUMENTS)
    identities: List[Dict[str, str]] = []
    for relative_path, path in selected:
        if not path.is_file():
            raise ProtocolError(f"required protocol document is missing: {relative_path}")
        identities.append({"path": relative_path, "sha256": protocol_document_sha256(path)})
    return identities


def protocol_identity_payload(
    *,
    scientific_version: str = SCIENTIFIC_VERSION,
    documents: Optional[Sequence[Tuple[str, Path]]] = None,
) -> Dict[str, Any]:
    return {
        "scientific_version": scientific_version,
        "documents": protocol_document_identities(documents=documents),
    }


def protocol_content_sha256() -> str:
    if P02_T008_EVOLVEGCNH_PROTOCOL_PATH.is_file():
        return protocol_document_sha256(P02_T008_EVOLVEGCNH_PROTOCOL_PATH)
    return content_sha256(protocol_identity_payload())


def require_finalized_protocol(identity: Mapping[str, Any]) -> None:
    """校验研究侧冻结绑定文件与协议文档内容哈希完整一致。"""
    from . import resources

    try:
        binding = json.loads(P02_T008_EVOLVEGCNH_BINDING_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ProtocolError(
            f"formal T008 EvolveGCN-H work requires a frozen binding at {P02_T008_EVOLVEGCNH_BINDING_PATH}"
        ) from exc
    expected_identity = protocol_identity_payload(
        scientific_version=SCIENTIFIC_VERSION,
        documents=DEFAULT_PROTOCOL_DOCUMENTS,
    )
    expected_allowed_plan = {
        "datasets": ["r0", "region", "r1"],
        "mode": "count",
        "model": "EvolveGCNH",
        "graph_modes": ["real", "no_edge", "shuffled"],
        "shuffle_seeds": [0, 1, 2],
        "learning_rates": [0.001, 0.003, 0.01],
        "target_epochs": {"minimum": 500, "maximum": 1200},
        "maximum_target_epoch": 1200,
        "seeds": [0, 1, 2],
        "preprocessing": "train27-rms-scalar",
        "grad_clip": 1.0,
        "continuation": "same-condition-parent-linked",
        "control_trigger": {
            "metric": "validation_original_mse",
            "reference": "best_of_gru_and_lastvalue",
            "relative_gap_threshold": 0.05,
        },
    }
    expected_ledger = {
        "batch_id": resources.T008_EVOLVEGCNH_BATCH_ID,
        "path": "research/reports/p02-t008-evolvegcn-h-execution-20261211-01/ledger.json",
        "limit_seconds": BATCH_SECONDS,
        "single_fit_limit_seconds": FIT_SECONDS,
        "sample_10_limit_seconds": COST_SAMPLE_SECONDS,
        "min_available_memory_bytes": AVAILABLE_MEMORY_MIN_BYTES,
        "max_rss_bytes": MEMORY_STOP_BYTES,
        "min_free_disk_bytes": DISK_FREE_MIN_BYTES,
        "monitor_interval_seconds": MONITOR_INTERVAL_SECONDS,
    }
    expected_binding = {
        "version": 1,
        "scientific_version": SCIENTIFIC_VERSION,
        "protocol_identity": expected_identity,
        "allowed_plan": expected_allowed_plan,
        "ledger": expected_ledger,
    }
    if binding != expected_binding or identity != expected_identity:
        raise ProtocolError(
            "the T008 EvolveGCN-H research binding differs from its frozen protocol, plan ranges, or ledger specification"
        )


def validate_protocol_identity(
    provenance: Mapping[str, Any],
    *,
    scientific_version: Optional[str] = None,
    identity: Optional[Mapping[str, Any]] = None,
) -> None:
    version = provenance.get("scientific_version")
    expected_version = scientific_version or SCIENTIFIC_VERSION
    if version != expected_version:
        raise ProtocolError(
            f"saved evidence uses scientific version {version!r}; current entry requires {expected_version!r}"
        )
    expected = dict(identity) if identity is not None else protocol_identity_payload()
    actual = (provenance.get("protocol") or {}).get("identity")
    if actual != expected:
        raise ProtocolError("saved evidence is missing or has changed ordered protocol document identities")


def normalization_scale(square_sum: float, elements: int) -> float:
    """Return ``max(1, sqrt(sum(y^2)/(N*27)))`` from float64 sums."""
    if elements <= 0:
        raise ProtocolError("the training-only RMS needs at least one value")
    return max(1.0, math.sqrt(float(square_sum) / float(elements)))


def validate_dataset(data_name: str) -> str:
    if data_name not in DATASETS:
        raise ProtocolError(f"unsupported dataset {data_name!r}; supported: {list(DATASETS)}")
    return data_name


def validate_mode(mode: str) -> str:
    if mode not in MODES:
        raise ProtocolError(f"unsupported mode {mode!r}; supported: {list(MODES)}")
    return mode


def validate_model(model: str) -> str:
    if model not in MODELS:
        raise ProtocolError(f"unsupported model {model!r}; supported: {list(MODELS)}")
    return model


def validate_graph_mode(graph_mode: str) -> str:
    if graph_mode not in GRAPH_MODES:
        raise ProtocolError(
            f"unsupported graph_mode {graph_mode!r}; supported: {list(GRAPH_MODES)}"
        )
    return graph_mode


def validate_shuffle_seed(graph_mode: str, shuffle_seed: Optional[Any]) -> Optional[int]:
    validate_graph_mode(graph_mode)
    if graph_mode == "shuffled":
        if shuffle_seed is None:
            raise ProtocolError("graph_mode 'shuffled' requires --shuffle-seed 0|1|2")
        if isinstance(shuffle_seed, bool) or not isinstance(shuffle_seed, int):
            raise ProtocolError(f"shuffle_seed must be an integer, got {shuffle_seed!r}")
        if shuffle_seed not in SHUFFLE_SEEDS:
            raise ProtocolError(
                f"shuffle_seed {shuffle_seed} is outside {list(SHUFFLE_SEEDS)}"
            )
        return int(shuffle_seed)
    if shuffle_seed is not None:
        raise ProtocolError(
            f"graph_mode {graph_mode!r} must not carry a shuffle_seed (got {shuffle_seed!r})"
        )
    return None


def validate_purpose(purpose: str) -> str:
    if purpose not in PURPOSES:
        raise ProtocolError(f"unsupported purpose {purpose!r}; supported: {list(PURPOSES)}")
    return purpose


def validate_split() -> None:
    p01.validate_split_assertions(p01.MAIN_SPLIT)


def split_payload() -> Dict[str, Any]:
    validate_split()
    definition = p01.MAIN_SPLIT
    return {
        "name": definition.name,
        "fitting_month_count": definition.fitting_month_count,
        "train_starts": list(definition.train_starts),
        "validation_starts": list(definition.validation_starts),
        "test_starts": list(definition.evaluation_starts),
        "omitted_starts": list(definition.omitted_starts),
        "omitted_reasons": {
            str(start): reason for start, reason in definition.omitted_reason_map().items()
        },
        "train_target_months": list(definition.target_months_for("train")),
        "validation_target_months": list(definition.target_months_for("validation")),
        "test_target_months": list(definition.eval_target_months),
        "input_length": p01.INPUT_LENGTH,
        "horizon": p01.HORIZON,
        "months": list(p01.MONTHS),
    }


def train_observation_months() -> Tuple[str, ...]:
    return p01.TRAIN_OBSERVATION_MONTHS


def fit_observation_month_count() -> int:
    """训练与验证窗口所需唯一观测月总数（0..29 即 30 个月）。"""
    definition = p01.MAIN_SPLIT
    starts = list(definition.train_starts) + list(definition.validation_starts)
    return int(max(start + p01.INPUT_LENGTH + p01.HORIZON for start in starts))


def summary_statistics(values: Sequence[float]) -> Dict[str, Optional[float]]:
    clean = [float(value) for value in values]
    if not clean:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "std_pop": None,
            "min": None,
            "max": None,
        }
    return {
        "count": len(clean),
        "mean": float(statistics.fmean(clean)),
        "median": float(statistics.median(clean)),
        "std_pop": float(statistics.pstdev(clean)),
        "min": float(min(clean)),
        "max": float(max(clean)),
    }


def published_demand_spec(data_name: str) -> Mapping[str, Any]:
    validate_dataset(data_name)
    return PUBLISHED_DEMAND[data_name]


def published_graph_spec(data_name: str) -> Mapping[str, int]:
    validate_dataset(data_name)
    return PUBLISHED_GRAPH[data_name]


@dataclass(frozen=True)
class FitConfig:
    """单条 EvolveGCN-H 轨迹运行配置。"""

    model: str = "EvolveGCNH"
    graph_mode: str = "real"
    shuffle_seed: Optional[int] = None
    seed: int = 0
    learning_rate: float = 1e-3
    epochs: int = DEFAULT_EPOCHS
    grad_clip: float = GRAD_CLIP_NORM
    threads: int = 1
    device: str = "cpu"
    diagnostic_epochs: Tuple[int, ...] = DEFAULT_DIAGNOSTIC_EPOCHS
    allowed_learning_rates: Tuple[float, ...] = field(default=(), repr=False, compare=False)

    def validate(
        self,
        tier: Optional[Any] = None,
        allowed_learning_rates: Optional[Sequence[float]] = None,
        expected_graph_mode: Optional[str] = None,
    ) -> "FitConfig":
        validate_model(self.model)
        validate_graph_mode(self.graph_mode)
        validate_shuffle_seed(self.graph_mode, self.shuffle_seed)
        if expected_graph_mode is not None and self.graph_mode != expected_graph_mode:
            raise ProtocolError(
                f"graph_mode {self.graph_mode!r} does not match resolved plan graph_mode {expected_graph_mode!r}"
            )
        if self.device not in {"cpu", "cuda"}:
            raise ProtocolError("device must be 'cpu' or 'cuda'")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ProtocolError(f"seed must be a nonnegative integer, got {self.seed!r}")
        allowed_rates = tuple(
            float(v)
            for v in (
                allowed_learning_rates
                or self.allowed_learning_rates
                or getattr(tier, "allowed_learning_rates", ())
                or LR_CANDIDATES
            )
        )
        if float(self.learning_rate) not in allowed_rates:
            raise ProtocolError(
                f"learning rate {self.learning_rate!r} is outside the resolved candidate set {list(allowed_rates)}"
            )
        if isinstance(self.epochs, bool) or not isinstance(self.epochs, int) or self.epochs <= 0:
            raise ProtocolError(f"epochs must be a positive integer, got {self.epochs!r}")
        if not isinstance(self.grad_clip, (int, float)) or isinstance(self.grad_clip, bool) or float(self.grad_clip) <= 0:
            raise ProtocolError("grad_clip must be a positive number")
        if isinstance(self.threads, bool) or not isinstance(self.threads, int) or self.threads != 1:
            raise ProtocolError("threads must be 1 for deterministic execution")
        if tier is None:
            if self.epochs < MIN_TARGET_EPOCHS or self.epochs > MAX_TARGET_EPOCHS:
                raise ProtocolError(
                    f"epochs {self.epochs} must be in [{MIN_TARGET_EPOCHS}, {MAX_TARGET_EPOCHS}]"
                )
            if not self.diagnostic_epochs or tuple(self.diagnostic_epochs)[-1] != self.epochs:
                raise ProtocolError("diagnostic_epochs must end at epochs")
        else:
            expected_epochs = int(getattr(tier, "epochs"))
            expected_diagnostics = tuple(int(v) for v in getattr(tier, "diagnostic_epochs"))
            if self.epochs != expected_epochs:
                raise ProtocolError(
                    f"epochs {self.epochs} does not match resolved tier budget {expected_epochs}"
                )
            if tuple(self.diagnostic_epochs) != expected_diagnostics:
                raise ProtocolError(
                    f"diagnostic epochs {list(self.diagnostic_epochs)} do not match resolved tier diagnostics {list(expected_diagnostics)}"
                )
        return self

    def deviations(self, tier: Optional[Any] = None) -> List[str]:
        issues: List[str] = []
        if self.seed not in SEEDS:
            issues.append(f"seed {self.seed} is outside {list(SEEDS)}")
        if float(self.grad_clip) != GRAD_CLIP_NORM:
            issues.append(f"grad_clip {self.grad_clip} != {GRAD_CLIP_NORM}")
        if self.threads != 1:
            issues.append(f"threads {self.threads} != 1")
        if tier is not None:
            if self.epochs != int(getattr(tier, "epochs")):
                issues.append(f"epochs {self.epochs} != tier {getattr(tier, 'epochs')}")
            if tuple(self.diagnostic_epochs) != tuple(int(v) for v in getattr(tier, "diagnostic_epochs")):
                issues.append("diagnostic_epochs differ from tier")
        else:
            if not (MIN_TARGET_EPOCHS <= self.epochs <= MAX_TARGET_EPOCHS):
                issues.append(f"epochs {self.epochs} outside {MIN_TARGET_EPOCHS}..{MAX_TARGET_EPOCHS}")
        return issues

    def to_payload(self) -> Dict[str, Any]:
        return {
            "model": self.model,
            "graph_mode": self.graph_mode,
            "shuffle_seed": self.shuffle_seed,
            "seed": int(self.seed),
            "learning_rate": float(self.learning_rate),
            "epochs": int(self.epochs),
            "window_size": WINDOW_SIZE,
            "horizon": HORIZON,
            "grad_clip": float(self.grad_clip),
            "threads": int(self.threads),
            "device": self.device,
            "diagnostic_epochs": [int(v) for v in self.diagnostic_epochs],
        }

    @classmethod
    def from_payload(
        cls,
        payload: Mapping[str, Any],
        *,
        tier: Optional[Any] = None,
        allowed_learning_rates: Optional[Sequence[float]] = None,
        expected_graph_mode: Optional[str] = None,
    ) -> "FitConfig":
        return cls(
            model=str(payload["model"]),
            graph_mode=str(payload.get("graph_mode", "real")),
            shuffle_seed=payload.get("shuffle_seed"),
            seed=int(payload["seed"]),
            learning_rate=float(payload["learning_rate"]),
            epochs=int(payload["epochs"]),
            grad_clip=float(payload["grad_clip"]),
            threads=int(payload.get("threads", 1)),
            device=str(payload.get("device", "cpu")),
            diagnostic_epochs=tuple(int(v) for v in payload["diagnostic_epochs"]),
            allowed_learning_rates=tuple(float(v) for v in (allowed_learning_rates or ())),
        ).validate(
            tier=tier,
            allowed_learning_rates=allowed_learning_rates,
            expected_graph_mode=expected_graph_mode,
        )


def condition_identity(
    config: FitConfig,
    *,
    dataset: str,
    mode: str,
    data_sha256: str,
    keys_sha256: str,
    protocol_sha256: str,
    source_edges_sha256: str,
    exec_edges_sha256: str,
    coverage_sha256: str,
    plan_sha256: Optional[str] = None,
    tier_id: Optional[str] = None,
    tier: Optional[Any] = None,
    scientific_version: str = SCIENTIFIC_VERSION,
    document_identities: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "scientific_version": scientific_version,
        "dataset": dataset,
        "mode": mode,
        "model": config.model,
        "graph_mode": config.graph_mode,
        "shuffle_seed": config.shuffle_seed,
        "seed": int(config.seed),
        "learning_rate": float(config.learning_rate),
        "epochs": int(config.epochs),
        "grad_clip": float(config.grad_clip),
        "threads": int(config.threads),
        "device": config.device,
        "diagnostic_epochs": [int(v) for v in config.diagnostic_epochs],
        "data_sha256": data_sha256,
        "keys_sha256": keys_sha256,
        "protocol_sha256": protocol_sha256,
        "source_edges_sha256": source_edges_sha256,
        "exec_edges_sha256": exec_edges_sha256,
        "coverage_sha256": coverage_sha256,
        "split": "P1-count-L6-H3-v3/main",
        "preprocessing": "train27-rms-scalar",
    }
    if plan_sha256 is not None:
        payload["plan_sha256"] = plan_sha256
    if tier_id is not None:
        payload["tier_id"] = str(tier_id)
    if tier is not None:
        payload["tail_start_epoch"] = int(getattr(tier, "tail_start_epoch"))
        payload["tail_end_epoch"] = int(getattr(tier, "tail_end_epoch"))
    if document_identities is not None:
        payload["documents"] = [dict(item) for item in document_identities]
    return {
        "condition_id": content_sha256(payload),
        "fields": payload,
    }
