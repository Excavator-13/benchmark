"""T012 scientific identity, environment segments, checkpoints and migration."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import socket
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .. import artifacts as t008_artifacts
from .. import checkpoints as ev_checkpoints
from .. import model as ev_model
from .. import protocol as t008_protocol
from . import protocol as ab_protocol


class CheckpointError(ValueError):
    """Integrity/identity failure of a T012 checkpoint."""


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def structural_sha256(payload: Any) -> str:
    """Deterministic SHA-256 for checkpoint payloads containing tensors/arrays."""
    digest = hashlib.sha256()

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            digest.update(b"D{")
            for key in sorted(value, key=str):
                digest.update(str(key).encode("utf-8"))
                digest.update(b"=")
                walk(value[key])
                digest.update(b";")
            digest.update(b"}")
        elif isinstance(value, (list, tuple)):
            digest.update(b"L[")
            for item in value:
                walk(item)
                digest.update(b",")
            digest.update(b"]")
        elif isinstance(value, np.ndarray):
            arr = np.ascontiguousarray(value)
            digest.update(b"A")
            digest.update(str(arr.dtype).encode())
            digest.update(str(tuple(arr.shape)).encode())
            digest.update(arr.tobytes())
        elif hasattr(value, "detach") and hasattr(value, "cpu"):
            arr = value.detach().to("cpu").contiguous().numpy()
            walk(arr)
        elif isinstance(value, (bytes, bytearray)):
            digest.update(b"B" + bytes(value))
        else:
            digest.update(b"J" + json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    walk(payload)
    return digest.hexdigest()


def scientific_identity_payload(
    config: ab_protocol.AblationConfig,
    spec: ab_protocol.TrajectorySpec,
    *,
    data_identity: Mapping[str, Any],
    graph_binding: Mapping[str, Any],
    training_rms: Mapping[str, Any],
    init_digest: str,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "scientific_version": ab_protocol.SCIENTIFIC_VERSION,
        "protocol_identity_sha256": ab_protocol.protocol_identity_sha256(),
        "grain": config.grain,
        "trajectory_id": spec.trajectory_id,
        "model_seed": int(spec.model_seed),
        "repeat_role": spec.repeat_role,
        "branch": spec.branch,
        "graph_seed": spec.graph_seed,
        "graph_mode": spec.graph_mode,
        "shuffle_seed": spec.shuffle_seed,
        "learning_rate": float(spec.learning_rate),
        "epochs": int(config.epochs),
        "updates_per_epoch": int(ab_protocol.UPDATES_PER_EPOCH),
        "optimizer": {
            "name": "Adam",
            "betas": list(ab_protocol.ADAM_BETAS),
            "eps": float(ab_protocol.ADAM_EPS),
            "weight_decay": float(ab_protocol.WEIGHT_DECAY),
            "grad_clip_norm": float(ab_protocol.GRAD_CLIP_NORM),
            "scheduler": None,
            "early_stopping": False,
        },
        "precision": {
            "compute_dtype": "float32",
            "accumulation_dtype": "float32",
            "inverse_scale_and_reduce_dtype": "float64",
            "amp": False,
            "tf32": False,
            "deterministic_algorithms": True,
            "threads": int(ab_protocol.THREADS),
        },
        "selection": {
            "metric": "validation_MSE original_unit float64",
            "epoch_range": [1, int(config.epochs)],
            "tie_break": "earliest epoch on an exact tie",
            "initialization_selected": False,
        },
        "data": {
            "dataset": data_identity.get("dataset"),
            "key_columns": list(data_identity.get("key_columns") or []),
            "nodes": data_identity.get("nodes"),
            "node_keys_sha256": data_identity.get("node_keys_sha256"),
            "source_sha256": data_identity.get("source_sha256"),
            "train_starts": list(data_identity.get("train_starts") or []),
            "validation_starts": list(data_identity.get("validation_starts") or []),
            "test_starts": list(data_identity.get("test_starts") or []),
            "window_input": 6,
            "window_horizon": 3,
            "rms_months": 27,
            "rms_scale": training_rms.get("scale"),
            "rms_square_sum": training_rms.get("square_sum"),
            "rms_elements": training_rms.get("elements"),
        },
        "graph": {
            "branch": graph_binding.get("branch"),
            "graph_seed": graph_binding.get("graph_seed"),
            "graph_mode": graph_binding.get("graph_mode"),
            "shuffle_seed": graph_binding.get("shuffle_seed"),
            "node_count": graph_binding.get("node_count"),
            "published_identity_sha256": graph_binding.get("published_identity_sha256"),
            "source_edges_sha256": graph_binding.get("source_edges_sha256"),
            "nonself_edges_sha256": graph_binding.get("nonself_edges_sha256"),
            "exec_edges_sha256": graph_binding.get("exec_edges_sha256"),
            "coverage_sha256": graph_binding.get("coverage_sha256"),
            "self_loop_policy": "explicit_unit_self_loops_one_per_node",
            "model_add_self_loops": False,
            "adjacency_cache": False,
        },
        "implementation_semantics": {
            "model": "EvolveGCNH",
            "summary": "global TopK=6 stable descending score, canonical node order tie",
            "weight_evolution": "single-layer GRU(6,6), independent of edges in the same step",
            "convolution": "symmetric normalized GCN, explicit unit self-loops, uncached",
            "head": "ReLU + shared Linear(6,3)",
            "traversal": "19 train windows BPTT, validation/test cold start, test 4-window state carry",
        },
        "init_digest": init_digest,
    }
    payload["identity_sha256"] = ab_protocol.content_sha256(payload)
    return payload


def identity_diff(saved: Mapping[str, Any], current: Mapping[str, Any], prefix: str = "") -> List[str]:
    """Return dotted paths where two scientific identities differ."""
    diffs: List[str] = []
    keys = sorted(set(saved) | set(current))
    for key in keys:
        left = saved.get(key) if isinstance(saved, Mapping) else None
        right = current.get(key) if isinstance(current, Mapping) else None
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(left, Mapping) and isinstance(right, Mapping):
            diffs.extend(identity_diff(left, right, path))
        elif left != right:
            diffs.append(f"{path}: {left!r} != {right!r}")
    return diffs


def capture_environment(device: str, *, stage: str) -> Dict[str, Any]:
    base = t008_artifacts.capture_environment(device)
    packages = base.get("packages") or {}
    cuda = base.get("cuda") or {}
    actual_device = "cpu"
    try:
        import torch

        if device == "cuda" and torch.cuda.is_available():
            actual_device = "cuda"
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
            gpu_model = props.name
            gpu_ordinal = int(torch.cuda.current_device())
        else:
            gpu_model = "unknown"
            gpu_ordinal = "unknown"
    except Exception:
        gpu_model = str(cuda.get("name", "unknown"))
        gpu_ordinal = "unknown"
    env = {
        "scientific_version": ab_protocol.SCIENTIFIC_VERSION,
        "stage": str(stage),
        "recorded": ab_protocol.utc_now(),
        "hostname": socket.gethostname() or "unknown",
        "cwd": str(Path.cwd()),
        "repo_root": str(t008_artifacts.repo_root()),
        "platform": base.get("platform", "unknown"),
        "system": base.get("system", "unknown"),
        "kernel": platform.release() or "unknown",
        "machine": base.get("machine", "unknown"),
        "python_version": base.get("python_version", "unknown"),
        "python_executable": base.get("python_executable", sys.executable),
        "packages": packages,
        "torch_version": packages.get("torch", "unknown"),
        "device_requested": str(device),
        "device_actual": actual_device,
        "gpu_model": gpu_model,
        "gpu_ordinal": gpu_ordinal,
        "gpu_capability": list(cuda.get("capability") or []) or "unknown",
        "driver_version": str(cuda.get("runtime_version", "unknown")),
        "runtime_version": str(cuda.get("runtime_version", "unknown")),
        "cudnn_version": cuda.get("cudnn_version", "unknown"),
        "cublas_workspace_config": cuda.get("cublas_workspace_config", "unknown"),
        "thread_environment": base.get("thread_environment", {}),
        "determinism": base.get("determinism", {}),
        "precision_policy": {
            "compute_dtype": "float32",
            "amp": False,
            "tf32": False,
            "deterministic_algorithms": True,
            "threads": int(ab_protocol.THREADS),
        },
    }
    return env


ENV_TRACE_FIELDS = (
    "hostname",
    "cwd",
    "repo_root",
    "platform",
    "system",
    "kernel",
    "machine",
    "python_version",
    "python_executable",
    "packages",
    "device_requested",
    "device_actual",
    "gpu_model",
    "gpu_ordinal",
    "driver_version",
    "runtime_version",
    "cudnn_version",
    "cublas_workspace_config",
    "precision_policy",
)


def environment_diff(previous: Mapping[str, Any], current: Mapping[str, Any]) -> Dict[str, Any]:
    diff: Dict[str, Any] = {}
    for field in ENV_TRACE_FIELDS:
        before = previous.get(field, "unknown")
        after = current.get(field, "unknown")
        if before != after:
            diff[field] = {"before": before, "after": after}
    return diff


def append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(_jsonable(payload), ensure_ascii=False, sort_keys=True) + "\n")


def append_environment_segment(delivery_dir: Path, env: Mapping[str, Any]) -> Dict[str, Any]:
    record = dict(env)
    record["segment_id"] = ab_protocol.content_sha256(
        {"env": env, "recorded": env.get("recorded"), "nonce": os.getpid()}
    )[:16]
    append_jsonl(Path(delivery_dir) / ab_protocol.ENV_SEGMENTS_FILE, record)
    return record


def load_environment_segments(delivery_dir: Path) -> List[Dict[str, Any]]:
    path = Path(delivery_dir) / ab_protocol.ENV_SEGMENTS_FILE
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def append_migration_record(delivery_dir: Path, payload: Mapping[str, Any]) -> None:
    append_jsonl(Path(delivery_dir) / ab_protocol.MIGRATIONS_FILE, payload)


def load_migration_records(delivery_dir: Path) -> List[Dict[str, Any]]:
    path = Path(delivery_dir) / ab_protocol.MIGRATIONS_FILE
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sealed_payload(payload: Mapping[str, Any]) -> Dict[str, Any]:
    doc = dict(payload)
    doc.pop("payload_sha256", None)
    doc["payload_sha256"] = structural_sha256(doc)
    return doc


def verify_sealed(payload: Mapping[str, Any]) -> None:
    recorded = payload.get("payload_sha256")
    if not recorded:
        raise CheckpointError("checkpoint payload has no payload_sha256 seal")
    body = dict(payload)
    body.pop("payload_sha256", None)
    if structural_sha256(body) != recorded:
        raise CheckpointError("checkpoint payload digest mismatch (corrupt or edited checkpoint)")


CHECKPOINT_FOOTER = b"\nT012-SHA256:"
CHECKPOINT_FOOTER_SIZE = len(CHECKPOINT_FOOTER) + 64


def _checkpoint_file_digest(handle: Any, size: int) -> bytes:
    digest = hashlib.sha256()
    handle.seek(0)
    while size:
        chunk = handle.read(min(size, 1024 * 1024))
        if not chunk:
            raise CheckpointError("truncated checkpoint")
        digest.update(chunk)
        size -= len(chunk)
    return digest.hexdigest().encode("ascii")


def _seal_checkpoint_file(path: Path) -> None:
    with path.open("r+b") as handle:
        size = handle.seek(0, os.SEEK_END)
        digest = _checkpoint_file_digest(handle, size)
        handle.write(CHECKPOINT_FOOTER + digest)
        handle.flush()
        os.fsync(handle.fileno())


def save_checkpoint(path: Path, payload: Mapping[str, Any]) -> Dict[str, Any]:
    doc = sealed_payload({**payload, "inline_file_sha256": True})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        candidate = Path(staging) / path.name
        ev_checkpoints.save_atomic(candidate, doc)
        _seal_checkpoint_file(candidate)
        os.replace(candidate, path)
    return doc


def load_checkpoint(path: Path) -> Dict[str, Any]:
    import torch

    path = Path(path)
    if not path.is_file():
        raise CheckpointError(f"missing checkpoint: {path}")
    with path.open("rb") as handle:
        size = handle.seek(0, os.SEEK_END)
        inline = False
        if size >= CHECKPOINT_FOOTER_SIZE:
            body_size = size - CHECKPOINT_FOOTER_SIZE
            handle.seek(body_size)
            footer = handle.read()
            inline = footer.startswith(CHECKPOINT_FOOTER)
            if inline and footer[len(CHECKPOINT_FOOTER):] != _checkpoint_file_digest(handle, body_size):
                raise CheckpointError(f"checkpoint file hash mismatch for {path}")
        try:
            handle.seek(0)
            payload = torch.load(handle, map_location="cpu", weights_only=False)
        except Exception as exc:
            raise CheckpointError(f"corrupt checkpoint {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise CheckpointError(f"checkpoint {path} is not a dictionary payload")
    if payload.get("scientific_version") != ab_protocol.SCIENTIFIC_VERSION:
        raise CheckpointError(
            f"checkpoint {path} is not a T012 v2 checkpoint "
            f"(scientific_version={payload.get('scientific_version')!r})"
        )
    verify_sealed(payload)
    if payload.get("inline_file_sha256") and not inline:
        raise CheckpointError(f"missing inline checkpoint file hash for {path}")
    if not inline:
        sidecar = path.with_name(path.name + ".sha256")
        if sidecar.is_file() and sidecar.read_text(encoding="utf-8").strip() != ab_protocol.sha256_file(path):
            raise CheckpointError(f"checkpoint file hash mismatch for {path}")
    return payload


def verify_checkpoint_identity(
    payload: Mapping[str, Any],
    *,
    identity: Mapping[str, Any],
    trajectory_id: str,
    attempt: int,
) -> None:
    if payload.get("trajectory_id") != trajectory_id:
        raise CheckpointError(
            f"checkpoint trajectory_id {payload.get('trajectory_id')!r} != {trajectory_id!r}"
        )
    if int(payload.get("attempt", -1)) != int(attempt):
        raise CheckpointError("checkpoint attempt differs from the requested attempt")
    saved = payload.get("scientific_identity") or {}
    diffs = identity_diff(saved, identity)
    if diffs or saved.get("identity_sha256") != identity.get("identity_sha256"):
        raise CheckpointError(
            "checkpoint scientific identity differs: " + "; ".join(diffs[:10])
        )
    completed = int(payload.get("completed_epoch", 0))
    updates = int(payload.get("updates", -1))
    if updates != completed * ab_protocol.UPDATES_PER_EPOCH:
        raise CheckpointError("checkpoint updates do not equal completed epochs")
    history = payload.get("history") or []
    if len(history) != completed:
        raise CheckpointError("checkpoint history length differs from completed_epoch")
    epochs = [int(record.get("epoch", -1)) for record in history]
    if epochs != list(range(1, completed + 1)):
        raise CheckpointError("checkpoint history epochs are not contiguous 1..completed_epoch")
    if int(payload.get("next_epoch", completed + 1)) != completed + 1:
        raise CheckpointError("checkpoint next_epoch is inconsistent")


def replay_validation(
    *,
    model_state: Mapping[str, Any],
    arrays: Any,
    graph: Any,
    fit_config: Any,
    scale: float,
    saved_prediction: np.ndarray,
    saved_mae: float,
    saved_device: str,
    current_device: str,
) -> Dict[str, Any]:
    """Reload the checkpoint model and recompute its latest validation output."""
    import torch
    from benchmark.nograph_baseline import metrics as p01_metrics

    ev_model.set_determinism(
        int(fit_config.seed), int(fit_config.threads), str(current_device)
    )
    model = ev_model.build_model(
        int(arrays.node_count), fit_config, add_self_loops=False
    )
    model.load_state_dict(
        {
            name: tensor.to(device=current_device, dtype=torch.float32)
            for name, tensor in model_state.items()
        }
    )
    pred, _ = ev_model.predict_sequence(
        model,
        arrays.validation_inputs,
        graph.edge_index_array(),
        float(scale),
        str(current_device),
    )
    metric = p01_metrics.error_metrics(pred, arrays.validation_targets)
    current_mae = float(metric["MAE"])
    saved = np.asarray(saved_prediction, dtype=np.float64)
    if saved.shape != pred.shape:
        raise CheckpointError(
            f"replay prediction shape {pred.shape} differs from saved {saved.shape}"
        )
    max_abs_diff = float(np.max(np.abs(pred - saved))) if pred.size else 0.0
    norm_diff = float(abs(current_mae - float(saved_mae)) / max(1.0, float(saved_mae), current_mae))
    tolerance = (
        ab_protocol.REPLAY_TOLERANCE_CUDA
        if str(saved_device) == "cuda" or str(current_device) == "cuda"
        else ab_protocol.REPLAY_TOLERANCE_CPU
    )
    return {
        "current_MAE": current_mae,
        "saved_MAE": float(saved_mae),
        "normalized_MAE_diff": norm_diff,
        "max_abs_prediction_diff": max_abs_diff,
        "tolerance": tolerance,
        "device_tolerance": (
            "cuda" if str(saved_device) == "cuda" or str(current_device) == "cuda" else "cpu"
        ),
        "saved_device": str(saved_device),
        "current_device": str(current_device),
        "passed": bool(norm_diff <= tolerance),
    }
