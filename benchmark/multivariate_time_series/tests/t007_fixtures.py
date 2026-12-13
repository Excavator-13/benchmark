"""Fixture builders for the T007 published-graph comparison tests."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from benchmark.multivariate_time_series.published_graph_comparison import protocol
from benchmark.nograph_baseline import data as p01_data
from benchmark.nograph_baseline import protocol as p01


def keys_for(dataset: str, nodes: int, context: int = 0) -> List[Tuple[int, int]]:
    if dataset == "r1":
        return [(context, index) for index in range(nodes)]
    return [(context, index) for index in range(nodes)]


def synthetic_signal(nodes: int, *, seed: int = 7, zero_rows: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    signal = rng.integers(0, 25, size=(nodes, p01.N_MONTHS)).astype(np.float64)
    for row in range(min(zero_rows, max(0, nodes - 2))):
        signal[row, :] = 0.0
    # A distinct seasonal pattern so windows are not interchangeable.
    for index in range(nodes):
        signal[index, :] += float(index % 3)
    return signal


def edge_rows(
    dataset: str,
    edges: Sequence[Tuple[int, int]],
    context: int = 0,
) -> List[Tuple[int, int, int]]:
    return [(context, int(source), int(target)) for source, target in edges]


DEFAULT_EDGES: Tuple[Tuple[int, int], ...] = (
    (1, 0),
    (2, 0),
    (3, 1),
    (4, 5),
    (5, 6),
    (6, 7),
    (0, 7),
)


def write_demand(
    path: Path,
    dataset: str,
    keys: Sequence[Sequence[int]],
    signal: np.ndarray,
) -> Path:
    import pandas as pd

    key_columns = p01.node_key_columns(dataset, allow_r1=True)
    frame = {column: [row[index] for row in keys] for index, column in enumerate(key_columns)}
    for index, month in enumerate(p01.MONTHS):
        frame[month] = np.asarray(signal)[:, index]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(frame).to_parquet(path, index=False)
    return path


def write_graph(
    path: Path,
    dataset: str,
    rows: Sequence[Sequence[int]],
) -> Path:
    import pandas as pd

    context_columns = p01.context_columns(dataset, allow_r1=True)
    columns = list(context_columns) + ["row_id", "col_id"]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(list(rows), columns=columns).to_parquet(path, index=False)
    return path


def canonical_edges(
    keys: Sequence[Sequence[int]], rows: Sequence[Sequence[int]], dataset: str
) -> np.ndarray:
    width = len(p01.context_columns(dataset, allow_r1=True))
    index = {tuple(int(value) for value in row): position for position, row in enumerate(keys)}
    pairs = []
    for row in rows:
        values = [int(value) for value in row]
        context = tuple(values[:width])
        left = index.get(context + (values[width],))
        right = index.get(context + (values[width + 1],))
        if left is None or right is None:
            continue
        if left != right:
            pairs.append((left, right))
    if not pairs:
        return np.zeros((0, 2), dtype=np.int64)
    return np.unique(np.asarray(pairs, dtype=np.int64), axis=0)


def coverage_mask(keys: Sequence[Sequence[int]], edges: np.ndarray) -> np.ndarray:
    mask = np.zeros(len(keys), dtype=np.bool_)
    for source, target in np.asarray(edges, dtype=np.int64).reshape(-1, 2):
        if source != target:
            mask[int(source)] = True
            mask[int(target)] = True
    return mask


def write_coverage(
    path: Path,
    dataset: str,
    keys: Sequence[Sequence[int]],
    edges: np.ndarray,
    *,
    graph_sha256: str,
    graph_rows: int,
    mask: Optional[np.ndarray] = None,
    metadata_overrides: Optional[Dict[str, Any]] = None,
) -> Path:
    definition = (
        "context-qualified non-self endpoint coverage: a node has a neighbour "
        "when it is an endpoint (row_id or col_id) of a graph row whose "
        "row_id != col_id within the same context"
    )
    key_array = np.asarray(keys, dtype=np.int64)
    coverage = (
        coverage_mask(keys, edges) if mask is None else np.asarray(mask, dtype=np.bool_)
    )
    metadata = {
        "dataset": dataset,
        "definition": definition,
        "definition_id": protocol.COVERAGE_DEFINITION_ID,
        "key_columns": list(p01.node_key_columns(dataset, allow_r1=True)),
        "nodes": int(key_array.shape[0]),
        "provenance": {
            "definition": definition,
            "node_keys_sha256": p01_data.node_keys_sha256(key_array),
            "source_sha256": graph_sha256,
            "directed_source_rows": int(graph_rows),
            "self_loop_rows": 0,
            "source_path": "platform/path/that/must/not/matter.parquet",
        },
    }
    if metadata_overrides:
        metadata.update(metadata_overrides)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        np.savez(
            handle,
            mask=coverage,
            node_keys=key_array,
            metadata=np.array([json.dumps(metadata)]),
        )
    return path


def build_fixture(
    root: Path,
    *,
    dataset: str = "r0",
    nodes: int = 8,
    edges: Sequence[Tuple[int, int]] = DEFAULT_EDGES,
    signal: Optional[np.ndarray] = None,
    seed: int = 7,
    coverage_mask_override: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    root = Path(root)
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    keys = keys_for(dataset, nodes)
    values = synthetic_signal(nodes, seed=seed) if signal is None else np.asarray(signal)
    rows = edge_rows(dataset, edges)
    demand = write_demand(root / "demand.parquet", dataset, keys, values)
    graph = write_graph(root / "graph.parquet", dataset, rows)
    graph_sha = protocol.sha256_file(graph)
    canonical = canonical_edges(keys, rows, dataset)
    coverage = write_coverage(
        root / "coverage.npz",
        dataset,
        keys,
        canonical,
        graph_sha256=graph_sha,
        graph_rows=len(rows),
        mask=coverage_mask_override,
    )
    return {
        "root": root,
        "dataset": dataset,
        "keys": keys,
        "signal": values,
        "demand": demand,
        "graph": graph,
        "coverage": coverage,
        "rows": rows,
        "edges": canonical,
    }
