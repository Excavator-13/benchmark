"""运行目录预留、命名空间保护、源码/环境捕获与原子文件写入。"""

from __future__ import annotations

import json
import os
import platform
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np

from benchmark.nograph_baseline import artifacts as nb_artifacts
from benchmark.nograph_baseline import protocol as p01
from benchmark.nograph_baseline.data import iso_now, sha256_file

from . import protocol

MODULE_RELATIVE = "benchmark/evolvegcn_h_comparison"


class ArtifactError(RuntimeError):
    """输出目录命名空间冲突、缺少必须产物或写入失败时抛出。"""


RunExistsError = nb_artifacts.RunExistsError
RunDirectory = nb_artifacts.RunDirectory


def repo_root() -> Path:
    return p01.REPO_ROOT


def formal_root(repo: Optional[Path] = None) -> Path:
    return Path(repo or repo_root()) / "research" / "runs"


def development_root(repo: Optional[Path] = None) -> Path:
    return Path(repo or repo_root()) / "scratch" / "evolvegcn-h-comparison"


def blocks_root(purpose: str, repo: Optional[Path] = None) -> Path:
    root = formal_root(repo) if purpose == "formal" else development_root(repo)
    return root / "blocks"


def default_root(purpose: str, repo: Optional[Path] = None) -> Path:
    protocol.validate_purpose(purpose)
    return formal_root(repo) if purpose == "formal" else development_root(repo)


def _real_path(path: Path) -> Path:
    return Path(os.path.realpath(str(Path(path).expanduser())))


def is_within(child: Path, parent: Path) -> bool:
    resolved_child = _real_path(child)
    resolved_parent = _real_path(parent)
    return resolved_child == resolved_parent or resolved_parent in resolved_child.parents


def check_development_namespace(
    purpose: str, target: Path, repo: Optional[Path] = None
) -> Path:
    """拒绝落入受保护研究/归档/源码/数据目录（含别名）的开发输出。"""
    protocol.validate_purpose(purpose)
    resolved = _real_path(target)
    if purpose == "development":
        base = Path(repo or repo_root())
        protected = (
            formal_root(base),
            base / "research",
            base / "experiments_archive",
            base / "dataset",
            base / "benchmark",
        )
        for root in protected:
            if is_within(resolved, root):
                raise ArtifactError(
                    f"development output {target} resolves inside protected path {root}; "
                    "development evidence must stay under scratch/ or a temporary directory"
                )
    return resolved


def validate_run_id(run_id: str) -> str:
    try:
        return nb_artifacts.validate_run_id(run_id)
    except nb_artifacts.ArtifactError as exc:
        raise ArtifactError(str(exc)) from exc


def reserve_run(
    run_id: str,
    *,
    purpose: str,
    operation: str,
    output_root: Optional[Path] = None,
    repo: Optional[Path] = None,
) -> nb_artifacts.RunDirectory:
    protocol.validate_purpose(purpose)
    validate_run_id(run_id)
    root = Path(output_root) if output_root is not None else default_root(purpose, repo)
    target = Path(root) / run_id
    check_development_namespace(purpose, target, repo)
    run = nb_artifacts.RunDirectory(root, run_id, run_type=f"evolvegcn-h-{operation}")
    run.reserve()
    run.write_json(
        "status.json",
        {
            "run_id": run_id,
            "run_type": f"evolvegcn-h-{operation}",
            "state": "running",
            "purpose": purpose,
            "operation": operation,
            "updated": iso_now(),
        },
    )
    from . import resources

    resources.register_stage_output(run)
    return run


def reserve_block(
    block_id: str,
    *,
    purpose: str,
    operation: str,
    output_root: Optional[Path] = None,
    repo: Optional[Path] = None,
) -> nb_artifacts.RunDirectory:
    protocol.validate_purpose(purpose)
    validate_run_id(block_id)
    root = Path(output_root) if output_root is not None else blocks_root(purpose, repo)
    target = Path(root) / block_id
    check_development_namespace(purpose, target, repo)
    run = nb_artifacts.RunDirectory(root, block_id, run_type=f"evolvegcn-h-block-{operation}")
    run.reserve()
    run.write_json(
        "status.json",
        {
            "block_id": block_id,
            "run_type": f"evolvegcn-h-block-{operation}",
            "state": "running",
            "purpose": purpose,
            "operation": operation,
            "updated": iso_now(),
        },
    )
    from . import resources

    resources.register_stage_output(run)
    return run


def set_status(run: nb_artifacts.RunDirectory, state: str, **extra: Any) -> Dict[str, Any]:
    return run.set_status(state, **extra)


def runtime_source_paths(repo: Optional[Path] = None) -> List[str]:
    root = Path(repo or repo_root()).resolve()
    found: set = set()
    package_dir = root / MODULE_RELATIVE
    if package_dir.is_dir():
        for path in sorted(package_dir.glob("*.py")):
            if path.is_file():
                found.add(f"{MODULE_RELATIVE}/{path.name}")
    reused = (
        "benchmark/__init__.py",
        "benchmark/graph_method/models/evolvegcnh.py",
        "benchmark/nograph_baseline/protocol.py",
        "benchmark/nograph_baseline/data.py",
        "benchmark/nograph_baseline/metrics.py",
        "benchmark/nograph_baseline/baselines.py",
        "benchmark/nograph_baseline/ridge.py",
        "benchmark/nograph_baseline/artifacts.py",
        protocol.P02_T008_EVOLVEGCNH_PROTOCOL_REL,
    )
    for relative in reused:
        if (root / relative).is_file():
            found.add(relative)
    return sorted(found)


def capture_source(
    run: nb_artifacts.RunDirectory,
    repo: Optional[Path] = None,
    *,
    extra_paths: Sequence[str] = (),
) -> Dict[str, Any]:
    root = Path(repo or repo_root())
    paths = runtime_source_paths(root)
    for extra in extra_paths:
        if extra and extra not in paths:
            paths.append(extra)
    return nb_artifacts.capture_source(
        run,
        root,
        protocol_path=protocol.P02_T008_EVOLVEGCNH_PROTOCOL_PATH,
        runtime_paths=sorted(paths),
    )


def _optional_version(module_name: str) -> Optional[str]:
    try:
        mod = __import__(module_name)
        return str(getattr(mod, "__version__", "unknown"))
    except Exception:
        return None


def capture_environment(device: str = "cpu") -> Dict[str, Any]:
    """捕获 Python、核心包（含 PyG/PyG-Temporal）、线程与 CUDA 确定性环境。"""
    import pandas
    import pyarrow

    packages: Dict[str, Optional[str]] = {
        "numpy": np.__version__,
        "pandas": pandas.__version__,
        "pyarrow": pyarrow.__version__,
        "torch": None,
        "torch_geometric": None,
        "torch_geometric_temporal": None,
        "psutil": _optional_version("psutil"),
    }
    cuda = None
    try:
        import torch

        packages["torch"] = torch.__version__
        packages["torch_geometric"] = _optional_version("torch_geometric")
        packages["torch_geometric_temporal"] = _optional_version("torch_geometric_temporal")
        determinism = {
            "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
            "num_threads": int(torch.get_num_threads()),
            "default_dtype": str(torch.get_default_dtype()),
        }
        if device == "cuda" and torch.cuda.is_available():
            properties = torch.cuda.get_device_properties(torch.cuda.current_device())
            cuda = {
                "name": properties.name,
                "capability": [properties.major, properties.minor],
                "total_memory_bytes": int(properties.total_memory),
                "torch_version": torch.__version__,
                "runtime_version": torch.version.cuda,
                "cudnn_version": torch.backends.cudnn.version(),
                "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
                "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            }
            if getattr(properties, "uuid", None):
                cuda["uuid"] = str(properties.uuid)
    except ImportError:
        determinism = {"deterministic_algorithms": None, "num_threads": None, "default_dtype": None}

    thread_variables = {
        name: os.environ.get(name)
        for name in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        )
    }
    result: Dict[str, Any] = {
        "python_executable": sys.executable,
        "python_version": sys.version,
        "python_version_info": list(sys.version_info[:3]),
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "packages": packages,
        "thread_environment": thread_variables,
        "determinism": determinism,
        "device": device,
        "threads": 1,
        "repo_root": str(repo_root()),
    }
    if device == "cuda":
        result["cuda"] = cuda
    return result


def write_environment(run: nb_artifacts.RunDirectory, device: str = "cpu") -> Dict[str, Any]:
    environment = capture_environment(device)
    run.write_json("environment.json", environment)
    return environment


def write_command(run: nb_artifacts.RunDirectory, argv: Sequence[str], **extra: Any) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "argv": [str(item) for item in argv],
        "cwd": str(Path.cwd()),
        "module": "benchmark.evolvegcn_h_comparison",
        "python": sys.executable,
        "created": iso_now(),
    }
    payload.update(extra)
    run.write_json("command.json", payload)
    return payload


def write_summary(run: nb_artifacts.RunDirectory, text: str) -> Path:
    return run.write_text("summary.md", text if text.endswith("\n") else text + "\n")


def write_array_manifest(
    run: nb_artifacts.RunDirectory, relative_paths: Iterable[str]
) -> Dict[str, Any]:
    entries: Dict[str, Any] = {}
    for relative in relative_paths:
        path = run.path / relative
        if path.is_file():
            entries[relative] = {
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
    payload = {
        "format_version": protocol.ARTIFACT_FORMAT_VERSION,
        "generated": iso_now(),
        "algorithm": protocol.HASH_ALGORITHM,
        "arrays": entries,
        "required_for_recompute": [
            relative for relative in protocol.RECOMPUTE_ARRAYS if (run.path / relative).is_file()
        ],
    }
    run.write_json("arrays-sha256.json", payload)
    return payload


def provenance_payload(
    *,
    purpose: str,
    operation: str,
    config: Mapping[str, Any],
    roles: Mapping[str, Any],
    data_identity: Optional[Mapping[str, Any]],
    source_record: Mapping[str, Any],
    environment: Mapping[str, Any],
    plan: Mapping[str, Any],
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "artifact_format_version": protocol.ARTIFACT_FORMAT_VERSION,
        "scientific_version": plan["scientific_version"],
        "generated": iso_now(),
        "purpose": purpose,
        "operation": operation,
        "protocol": {
            "path": ", ".join(plan["snapshot"]["protocol_documents"]),
            "sha256": plan["protocol"]["sha256"],
            "version": plan["scientific_version"],
            "identity": plan["protocol"]["identity"],
        },
        "plan": dict(plan),
        "config": dict(config),
        "roles": dict(roles),
        "data": dict(data_identity) if data_identity is not None else None,
        "source": dict(source_record),
        "environment": dict(environment),
    }
    if extra:
        payload.update(extra)
    return payload


def safe_json(payload: Any) -> Any:
    if isinstance(payload, Mapping):
        return {str(key): safe_json(value) for key, value in payload.items()}
    if isinstance(payload, (list, tuple)):
        return [safe_json(value) for value in payload]
    if isinstance(payload, np.ndarray):
        return safe_json(payload.tolist())
    if isinstance(payload, np.floating):
        return float(payload)
    if isinstance(payload, np.integer):
        return int(payload)
    if isinstance(payload, np.bool_):
        return bool(payload)
    return payload


def write_json(run: nb_artifacts.RunDirectory, relative: str, payload: Any) -> Path:
    return run.write_json(relative, safe_json(payload))


def write_json_atomic(path: Path, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(safe_json(payload), indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return path


def read_json(path: Path) -> Any:
    if not Path(path).exists():
        raise ArtifactError(f"required artifact is missing: {path}")
    return json.loads(Path(path).read_text(encoding="utf-8"))
