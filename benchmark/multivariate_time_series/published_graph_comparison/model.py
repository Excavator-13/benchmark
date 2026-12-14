"""Fixed published-graph fusion around the shared T006 GRU.

``h'_v = h_v + alpha * mean_{u in N_in(v)} h_u`` is applied immediately before
the shared ``Linear(32, 3)`` head.  The neighbour set is the distinct, non-self
incoming endpoints of the published (or control) graph inside the same context.
A node with no incoming edge receives a zero message.  No new trainable tensor
is introduced, so all three methods keep the protocol's 3,459 parameters.

Training and inference both encode the complete context in canonical chunks and
only then aggregate, so an incoming neighbour in a different chunk still
contributes to the prediction and to the neighbour gradient.  ``alpha=0`` takes
the plain self forward path, which makes the same-weight equivalence check exact
rather than a floating-point approximation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from benchmark.multivariate_time_series.temporal import engine as t006_engine
from benchmark.multivariate_time_series.temporal import model as t006_model
from benchmark.multivariate_time_series.temporal import protocol as t006_protocol
from benchmark.nograph_baseline import protocol as p01

from . import protocol

__all__ = [
    "FusionForecaster",
    "NeighborIndex",
    "build_model",
    "build_optimizer",
    "parameter_report",
    "chunk_ranges",
    "neighbor_index",
    "hidden_state",
    "fuse_hidden",
    "forward_window",
    "window_squared_error",
    "predict",
    "predict_window",
]

INPUT_SIZE = 1


class FusionForecaster(nn.Module):
    """Shared single-layer GRU plus prediction head; fusion is parameter-free."""

    def __init__(
        self,
        model: str = protocol.MODEL,
        hidden_size: int = protocol.HIDDEN_SIZE,
        layers: int = protocol.LAYERS,
    ):
        super().__init__()
        kind = t006_protocol.validate_model(str(model).upper())
        if kind != "GRU":
            raise protocol.ProtocolError("T007 fixes the recurrent model to GRU")
        self.kind = kind
        self.hidden_size = int(hidden_size)
        self.layers = int(layers)
        self.rnn = nn.GRU(
            input_size=INPUT_SIZE,
            hidden_size=self.hidden_size,
            num_layers=self.layers,
            batch_first=True,
            dropout=0.0,
            bias=True,
        )
        self.head = nn.Linear(self.hidden_size, p01.HORIZON)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return the last-step output hidden state ``[B, H]``."""
        output, _ = self.rnn(x)
        return output[:, -1, :]

    def head_from(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.head(hidden)


def build_model(
    *,
    seed: int,
    hidden_size: int = protocol.HIDDEN_SIZE,
    layers: int = protocol.LAYERS,
    device: str = "cpu",
    threads: int = 1,
) -> FusionForecaster:
    """Build the model under the paired model seed's default initialization."""
    if device not in {"cpu", "cuda"}:
        raise protocol.ProtocolError("device must be 'cpu' or 'cuda'")
    if device == "cuda" and not torch.cuda.is_available():
        raise protocol.ProtocolError("CUDA was requested but is unavailable")
    t006_model.set_determinism(int(seed), int(threads), device)
    target = torch.device(device)
    model = FusionForecaster(protocol.MODEL, hidden_size, layers)
    return model.to(device=target, dtype=torch.float32)


def build_optimizer(model: nn.Module, learning_rate: float = protocol.LEARNING_RATE):
    if float(learning_rate) != protocol.LEARNING_RATE:
        raise protocol.ProtocolError(
            f"T007 fixes the learning rate at {protocol.LEARNING_RATE}, got {learning_rate}"
        )
    return torch.optim.Adam(
        model.parameters(),
        lr=float(learning_rate),
        betas=protocol.ADAM_BETAS,
        eps=protocol.ADAM_EPS,
        weight_decay=protocol.WEIGHT_DECAY,
        amsgrad=protocol.AMSGRAD,
    )


def parameter_report(model: nn.Module) -> Dict[str, Any]:
    observed = int(sum(p.numel() for p in model.parameters()))
    trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    return {
        "observed": observed,
        "trainable": trainable,
        "protocol_expected": protocol.PARAMETER_COUNT,
        "matches_protocol_architecture": observed == protocol.PARAMETER_COUNT,
    }


@dataclass(frozen=True)
class NeighborIndex:
    """Deterministic incoming-neighbour aggregation index."""

    target: np.ndarray  # int64 [E]
    source: np.ndarray  # int64 [E]
    counts: np.ndarray  # int64 [N]
    edges_sha256: str
    nodes: int

    @property
    def edge_count(self) -> int:
        return int(self.target.shape[0])

    def payload(self) -> Dict[str, Any]:
        return {
            "direction": "incoming: target <- source",
            "unique_binary_edges": self.edge_count,
            "nodes": int(self.nodes),
            "isolated_incoming_nodes": int((self.counts == 0).sum()),
            "max_in_degree": int(self.counts.max()) if self.counts.size else 0,
            "edges_sha256": self.edges_sha256,
            "aggregation": "deterministic index_add in (target, source) order",
        }


def neighbor_index(edges: np.ndarray, node_count: int) -> NeighborIndex:
    """Return distinct non-self incoming edges sorted deterministically."""
    array = np.asarray(edges, dtype=np.int64)
    if array.size == 0:
        array = np.zeros((0, 2), dtype=np.int64)
    if array.ndim != 2 or array.shape[1] != 2:
        raise protocol.ProtocolError(f"edges must be [E, 2], got {array.shape}")
    nonself = array[array[:, 0] != array[:, 1]]
    unique = np.unique(nonself, axis=0) if nonself.size else np.zeros((0, 2), dtype=np.int64)
    if unique.size:
        order = np.lexsort((unique[:, 0], unique[:, 1]))
        unique = np.ascontiguousarray(unique[order])
        targets = np.ascontiguousarray(unique[:, 1])
        sources = np.ascontiguousarray(unique[:, 0])
    else:
        targets = np.zeros(0, dtype=np.int64)
        sources = np.zeros(0, dtype=np.int64)
    counts = np.bincount(targets, minlength=int(node_count)).astype(np.int64)
    return NeighborIndex(
        target=targets,
        source=sources,
        counts=np.ascontiguousarray(counts),
        edges_sha256=_edges_sha256(unique),
        nodes=int(node_count),
    )


def _edges_sha256(edges: np.ndarray) -> str:
    import hashlib

    array = np.ascontiguousarray(np.asarray(edges, dtype="<i8"))
    digest = hashlib.sha256()
    digest.update(b"int64-le:")
    digest.update(str(tuple(array.shape)).encode("ascii"))
    digest.update(b"\0")
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def chunk_ranges(
    node_count: int, chunk: int, contexts: Optional[np.ndarray] = None
) -> List[Tuple[int, int]]:
    """Context-aligned contiguous canonical chunks (same rule as T006)."""
    return t006_engine.chunk_ranges(node_count, chunk, contexts)


def hidden_state(
    model: nn.Module,
    inputs: torch.Tensor,
    chunk: int,
    contexts: Optional[np.ndarray],
) -> torch.Tensor:
    """Encode every node of one window and concatenate in canonical order."""
    parts: List[torch.Tensor] = []
    for begin, end in chunk_ranges(int(inputs.shape[0]), int(chunk), contexts):
        parts.append(model.encode(inputs[begin:end].unsqueeze(-1)))
    return torch.cat(parts, dim=0)


def fuse_hidden(
    hidden: torch.Tensor,
    alpha: float,
    index: NeighborIndex,
    device: Any,
) -> torch.Tensor:
    """Apply ``h + alpha * mean(incoming neighbours)`` with zero messages."""
    if float(alpha) == 0.0:
        return hidden
    if index.edge_count == 0:
        return hidden
    target = torch.from_numpy(index.target).to(device=device, dtype=torch.long)
    source = torch.from_numpy(index.source).to(device=device, dtype=torch.long)
    counts = torch.from_numpy(index.counts).to(device=device, dtype=torch.float32)
    sums = torch.zeros_like(hidden)
    sums = sums.index_add(0, target, hidden.index_select(0, source))
    mean = sums / counts.clamp(min=1.0).unsqueeze(-1)
    return hidden + float(alpha) * mean


def forward_window(
    model: nn.Module,
    inputs: np.ndarray,
    *,
    scale: float,
    alpha: float,
    index: Optional[NeighborIndex],
    chunk: int,
    contexts: Optional[np.ndarray],
    device: str = "cpu",
) -> torch.Tensor:
    """Return original-unit predictions ``[N, 3]`` for one window."""
    values = np.asarray(inputs, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != p01.INPUT_LENGTH:
        raise protocol.ProtocolError(f"one window input must be [N, 6], got {values.shape}")
    target_device = torch.device(device)
    x = torch.from_numpy((values / float(scale)).astype(np.float32)).to(target_device)
    hidden = hidden_state(model, x, chunk, contexts)
    if index is not None and float(alpha) != 0.0:
        hidden = fuse_hidden(hidden, alpha, index, target_device)
    return model.head_from(hidden) * float(scale)


def window_squared_error(
    model: nn.Module,
    inputs: np.ndarray,
    targets: np.ndarray,
    *,
    scale: float,
    alpha: float,
    index: Optional[NeighborIndex],
    chunk: int,
    contexts: Optional[np.ndarray],
    denominator: int,
    device: str = "cpu",
) -> torch.Tensor:
    """Scaled squared error over the complete window, graph-aware."""
    from . import resources

    values = np.asarray(inputs, dtype=np.float64)
    labels = np.asarray(targets, dtype=np.float64)
    target_device = torch.device(device)
    x = torch.from_numpy((values / float(scale)).astype(np.float32)).to(target_device)
    resources.check_stage_budget()
    hidden = hidden_state(model, x, chunk, contexts)
    if index is not None and float(alpha) != 0.0:
        hidden = fuse_hidden(hidden, alpha, index, target_device)
    prediction = model.head_from(hidden)
    y = torch.from_numpy((labels / float(scale)).astype(np.float32)).to(target_device)
    error = prediction - y
    return (error * error).sum() / float(denominator)


@torch.no_grad()
def predict_window(
    model: nn.Module,
    inputs: np.ndarray,
    *,
    scale: float,
    alpha: float,
    index: Optional[NeighborIndex],
    chunk: int,
    contexts: Optional[np.ndarray],
    device: str = "cpu",
) -> np.ndarray:
    model.eval()
    prediction = forward_window(
        model,
        inputs,
        scale=scale,
        alpha=alpha,
        index=index,
        chunk=chunk,
        contexts=contexts,
        device=device,
    )
    return prediction.detach().to("cpu", dtype=torch.float64).numpy()


@torch.no_grad()
def predict(
    model: nn.Module,
    inputs: np.ndarray,
    *,
    scale: float,
    alpha: float,
    index: Optional[NeighborIndex],
    chunk: int,
    contexts: Optional[np.ndarray],
    device: str = "cpu",
    check_stop=None,
) -> np.ndarray:
    """Predict original-unit values for ``[windows, nodes, 6]`` inputs."""
    values = np.asarray(inputs, dtype=np.float64)
    if values.ndim != 3 or values.shape[2] != p01.INPUT_LENGTH:
        raise protocol.ProtocolError(
            f"predict inputs must be [windows, nodes, 6], got {values.shape}"
        )
    windows, nodes, _ = values.shape
    result = np.empty((windows, nodes, p01.HORIZON), dtype=np.float64)
    for window in range(windows):
        if check_stop is not None:
            check_stop()
        result[window] = predict_window(
            model,
            values[window],
            scale=scale,
            alpha=alpha,
            index=index,
            chunk=chunk,
            contexts=contexts,
            device=device,
        )
    return result
