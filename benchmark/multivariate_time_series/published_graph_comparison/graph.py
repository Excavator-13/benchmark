"""Published graph loading, canonical coverage and DDS v2 control graphs.

The loader maps published ``(context, row_id, col_id)`` rows onto the canonical
T006/P01 node order.  For ``r1`` the endpoints are skill IDs inside ``r1_id``;
for ``r0``/``region`` the context is a single id column.  A published graph is
only usable together with the offline per-node coverage bundle named by the T006
baseline follow-up: every bit and every key must match, independent of the
bundle's serialized path strings.

Shuffled controls reuse the DDS v2 context-local double-edge swap implemented in
``benchmark.graph_value_skeleton.shuffle``.  Controls are cached by
``(dataset, source graph, canonical keys, algorithm, graph seed)`` so the same
graph seed is reused across alpha, model seed and repeat.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from benchmark.graph_value_skeleton import graph as gvs_graph
from benchmark.graph_value_skeleton import shuffle as gvs_shuffle
from benchmark.nograph_baseline import data as p01_data
from benchmark.nograph_baseline import protocol as p01

from . import protocol

__all__ = [
    "GraphError",
    "ControlError",
    "PublishedGraph",
    "ShuffledControl",
    "load_published_graph",
    "graph_from_arrays",
    "compute_coverage",
    "read_coverage_bundle",
    "load_coverage_bundle",
    "build_shuffled_control",
    "assert_distinct_controls",
    "edge_set_sha256",
    "node_keys_sha256",
    "contexts_from_keys",
    "context_layout",
]

ROW_COLUMN = "row_id"
COLUMN_COLUMN = "col_id"
FORBIDDEN_FRAGMENTS = ("weight", "frequenc")


class GraphError(protocol.ProtocolError):
    """Raised when published graph or coverage evidence is invalid."""


class ControlError(protocol.ProtocolError):
    """Raised when a DDS v2 control is missing, duplicated or unusable."""

    def __init__(self, message: str, diagnostics: Optional[Mapping[str, Any]] = None):
        super().__init__(message)
        self.diagnostics = dict(diagnostics or {})


def node_keys_sha256(key_array: np.ndarray) -> str:
    return p01_data.node_keys_sha256(key_array)


def edge_set_sha256(edges: np.ndarray) -> str:
    return gvs_graph.edge_set_sha256(edges)


def contexts_from_keys(key_array: np.ndarray) -> List[Tuple[int, ...]]:
    return gvs_graph.context_layout(key_array, np.zeros((0, 2), dtype=np.int64)).contexts


def context_layout(
    key_array: np.ndarray, edges: np.ndarray
) -> gvs_graph.ContextLayout:
    return gvs_graph.context_layout(key_array, edges)


@dataclass
class PublishedGraph:
    """Unique binary directed published edges plus verified coverage."""

    dataset: str
    published: bool
    source_path: str
    source_sha256: str
    columns: Tuple[str, ...]
    raw_rows: int
    edges: np.ndarray
    node_keys: np.ndarray
    coverage: np.ndarray
    coverage_bundle: str
    coverage_metadata: Dict[str, Any]
    symmetry_rate: float
    block_diagonal: bool
    audit: Dict[str, Any] = field(default_factory=dict)

    @property
    def edge_count(self) -> int:
        return int(self.edges.shape[0])

    @property
    def node_count(self) -> int:
        return int(self.coverage.shape[0])

    @property
    def covered_nodes(self) -> int:
        return int(self.coverage.sum())

    def identity_payload(self) -> Dict[str, Any]:
        """Path-free identity used by training and report evidence."""
        return {
            "dataset": self.dataset,
            "published": self.published,
            "source_sha256": self.source_sha256,
            "columns": list(self.columns),
            "nodes": self.node_count,
            "node_keys_sha256": node_keys_sha256(self.node_keys),
            "raw_rows": int(self.raw_rows),
            "unique_edges": self.edge_count,
            "edges_sha256": edge_set_sha256(self.edges),
            "symmetry_rate": float(self.symmetry_rate),
            "block_diagonal": bool(self.block_diagonal),
            "coverage_definition_id": protocol.COVERAGE_DEFINITION_ID,
            "coverage_sha256": _coverage_sha256(self.coverage),
            "covered_nodes": self.covered_nodes,
        }

    def edge_arrays(self) -> Dict[str, np.ndarray]:
        return {
            "edges": np.ascontiguousarray(self.edges, dtype=np.int64),
            "node_keys": np.ascontiguousarray(self.node_keys, dtype=np.int64),
            "coverage": np.ascontiguousarray(self.coverage, dtype=np.bool_),
        }


def _coverage_sha256(mask: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(mask, dtype=np.bool_))
    return protocol.content_sha256(
        {"shape": list(array.shape), "bits": array.astype(np.uint8).tolist()}
    )


def _context_columns(dataset: str) -> Tuple[str, ...]:
    return p01.context_columns(dataset, allow_r1=True)


def _graph_path(dataset: str) -> Path:
    return p01.GRAPH_DIR / f"{dataset}.parquet"


def _validate_endpoints(frame: Any, columns: Sequence[str], dataset: str) -> np.ndarray:
    values = np.asarray(frame[list(columns)].to_numpy(dtype=np.float64))
    if values.ndim != 2:
        raise GraphError(f"{dataset}: graph endpoints must be two-dimensional")
    if not np.isfinite(values).all():
        raise GraphError(f"{dataset}: graph endpoints contain NaN or infinity")
    if not np.equal(values, np.floor(values)).all():
        raise GraphError(f"{dataset}: graph endpoints contain non-integer values")
    if (values > float(2**63 - 1)).any() or (values < float(-(2**63))).any():
        raise GraphError(f"{dataset}: graph endpoint is outside the int64 range")
    return np.ascontiguousarray(values.astype(np.int64))


def compute_coverage(
    key_array: np.ndarray, edges: np.ndarray
) -> np.ndarray:
    """Non-self endpoint coverage: a node has a neighbour as either endpoint."""
    keys = np.asarray(key_array, dtype=np.int64)
    mask = np.zeros(keys.shape[0], dtype=np.bool_)
    if edges.size:
        array = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
        nonself = array[array[:, 0] != array[:, 1]]
        if nonself.size:
            mask[np.unique(nonself.reshape(-1))] = True
    return np.ascontiguousarray(mask)


def _bundle_metadata(bundle: Any) -> Dict[str, Any]:
    if "metadata" not in bundle.files:
        raise GraphError("coverage bundle is missing the metadata array")
    raw = bundle["metadata"]
    try:
        text = str(raw.reshape(-1)[0]) if raw.dtype.kind in {"U", "S"} else str(raw.item())
    except (ValueError, IndexError) as exc:
        raise GraphError("coverage bundle metadata is unreadable") from exc
    try:
        return json.loads(text)
    except ValueError as exc:
        raise GraphError("coverage bundle metadata is not JSON") from exc


def read_coverage_bundle(path: Path) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        raise GraphError(f"coverage bundle does not exist: {path}")
    try:
        with np.load(path, allow_pickle=False) as bundle:
            if "mask" not in bundle.files or "node_keys" not in bundle.files:
                raise GraphError(
                    f"coverage bundle {path.name} must contain mask and node_keys"
                )
            mask = np.asarray(bundle["mask"], dtype=np.bool_)
            keys = np.asarray(bundle["node_keys"], dtype=np.int64)
            metadata = _bundle_metadata(bundle)
    except (OSError, ValueError) as exc:
        raise GraphError(f"cannot read coverage bundle {path.name}: {exc}") from exc
    return mask, keys, metadata


def load_coverage_bundle(
    dataset: str,
    *,
    key_array: np.ndarray,
    graph_sha256: str,
    graph_raw_rows: int,
    graph_edges: np.ndarray,
    path: Optional[Path] = None,
) -> Tuple[np.ndarray, Dict[str, Any], str]:
    """Verify the offline bundle bit by bit against the published graph."""
    bundle_path = Path(path) if path is not None else protocol.coverage_bundle_path(dataset)
    mask, bundle_keys, metadata = read_coverage_bundle(bundle_path)
    keys = np.asarray(key_array, dtype=np.int64)
    problems: List[str] = []
    if bundle_keys.shape != keys.shape or not np.array_equal(bundle_keys, keys):
        problems.append("canonical node order differs")
    if mask.shape != (keys.shape[0],):
        problems.append(f"mask shape {mask.shape} != {(keys.shape[0],)}")
    computed = compute_coverage(keys, graph_edges)
    if mask.shape == computed.shape and not np.array_equal(mask, computed):
        problems.append(
            f"coverage bits differ at {int(np.count_nonzero(mask != computed))} nodes"
        )
    if metadata.get("definition_id") != protocol.COVERAGE_DEFINITION_ID:
        problems.append(
            f"coverage definition {metadata.get('definition_id')!r} is not "
            f"{protocol.COVERAGE_DEFINITION_ID!r}"
        )
    if metadata.get("dataset") != dataset:
        problems.append(f"bundle dataset {metadata.get('dataset')!r} != {dataset!r}")
    if int(metadata.get("nodes", -1)) != keys.shape[0]:
        problems.append("bundle node count differs")
    if metadata.get("key_columns") != list(_key_columns(dataset)):
        problems.append("bundle key columns differ")
    provenance = metadata.get("provenance") or {}
    if provenance.get("node_keys_sha256") != node_keys_sha256(keys):
        problems.append("bundle node key SHA-256 differs")
    if provenance.get("source_sha256") != graph_sha256:
        problems.append("bundle source graph SHA-256 differs")
    if int(provenance.get("directed_source_rows", -1)) != int(graph_raw_rows):
        problems.append("bundle directed source row count differs")
    if int(provenance.get("self_loop_rows", -1)) != 0:
        problems.append("bundle recorded self-loop rows")
    if provenance.get("definition") != metadata.get("definition"):
        problems.append("bundle provenance definition differs")
    if problems:
        raise GraphError(
            f"{dataset}: coverage bundle {bundle_path.name} cannot authorize a fit "
            "or report: " + "; ".join(problems)
        )
    return computed, metadata, str(bundle_path)


def _key_columns(dataset: str) -> Tuple[str, ...]:
    return p01.node_key_columns(dataset, allow_r1=True)


def load_published_graph(
    dataset: str,
    key_array: np.ndarray,
    *,
    graph_path: Optional[Path] = None,
    coverage_path: Optional[Path] = None,
    published: Optional[bool] = None,
) -> PublishedGraph:
    """Read, validate and canonicalize a published graph table."""
    import pandas as pd

    protocol.validate_dataset(dataset)
    keys = np.asarray(key_array, dtype=np.int64)
    context_columns = _context_columns(dataset)
    path = Path(graph_path) if graph_path is not None else _graph_path(dataset)
    if published is None:
        published = path.resolve() == _graph_path(dataset).resolve() and path.is_file()
    if not path.is_file():
        raise GraphError(f"{dataset}: graph source does not exist: {path}")
    source_sha = protocol.sha256_file(path)
    try:
        frame = pd.read_parquet(path)
    except (OSError, ValueError) as exc:
        raise GraphError(f"{dataset}: cannot read graph source {path}: {exc}") from exc
    columns = tuple(str(column) for column in frame.columns)
    required = tuple(context_columns) + (ROW_COLUMN, COLUMN_COLUMN)
    missing = [column for column in required if column not in columns]
    if missing:
        raise GraphError(f"{dataset}: graph table is missing column(s) {missing}")
    forbidden = [
        column
        for column in columns
        if column not in required
        and any(fragment in column.lower() for fragment in FORBIDDEN_FRAGMENTS)
    ]
    if forbidden:
        raise GraphError(
            f"{dataset}: graph table must not carry weight/frequency column(s) {forbidden}"
        )
    extra = [column for column in columns if column not in required]
    if published and (extra or set(columns) != set(required)):
        raise GraphError(
            f"{dataset}: published graph columns must be exactly {list(required)}, "
            f"got {list(columns)}"
        )
    if int(frame.shape[0]) == 0:
        raise GraphError(f"{dataset}: graph source has no rows")

    endpoints = _validate_endpoints(frame, required, dataset)
    width = len(context_columns)
    contexts = endpoints[:, :width]
    row_ids = endpoints[:, width]
    col_ids = endpoints[:, width + 1]
    index = {
        tuple(int(value) for value in row): position
        for position, row in enumerate(keys.tolist())
    }
    sources: List[int] = []
    targets: List[int] = []
    unmatched: List[Dict[str, Any]] = []
    self_loops = 0
    for position in range(endpoints.shape[0]):
        context = tuple(int(value) for value in contexts[position])
        left = context + (int(row_ids[position]),)
        right = context + (int(col_ids[position]),)
        left_index = index.get(left)
        right_index = index.get(right)
        if left_index is None or right_index is None:
            if len(unmatched) < 5:
                unmatched.append(
                    {
                        "row": position,
                        "column": ROW_COLUMN if left_index is None else COLUMN_COLUMN,
                        "endpoint": list(left if left_index is None else right),
                    }
                )
            continue
        if left_index == right_index:
            self_loops += 1
            continue
        sources.append(left_index)
        targets.append(right_index)
    if unmatched:
        raise GraphError(
            f"{dataset}: graph endpoint(s) do not match canonical demand nodes: {unmatched}"
        )
    pairs = np.stack([np.asarray(sources), np.asarray(targets)], axis=1)
    edges = gvs_graph.canonical_edge_array(pairs)
    raw_rows = int(endpoints.shape[0])
    duplicate_rows = raw_rows - (len(sources) + self_loops)
    if published and self_loops:
        raise GraphError(f"{dataset}: published graph contains {self_loops} self-loop rows")
    if published and duplicate_rows:
        raise GraphError(f"{dataset}: published graph contains {duplicate_rows} duplicate rows")
    context_of = [
        tuple(int(value) for value in row[: keys.shape[1] - 1])
        for row in keys.tolist()
    ]
    cross_context = 0
    if edges.size:
        for source, target in edges.tolist():
            if context_of[source] != context_of[target]:
                cross_context += 1
    block_diagonal = cross_context == 0
    edge_set = {(int(a), int(b)) for a, b in edges.tolist()}
    reverse_present = sum(1 for a, b in edge_set if (b, a) in edge_set)
    symmetry = reverse_present / len(edge_set) if edge_set else 1.0

    if published:
        expected_rows = protocol.PUBLISHED_GRAPH_ROWS[dataset]
        expected_sha = protocol.PUBLISHED_GRAPH_SHA256[dataset]
        expected_nodes = protocol.PUBLISHED_NODES[dataset]
        problems = []
        if raw_rows != expected_rows:
            problems.append(f"row count {raw_rows} != {expected_rows}")
        if keys.shape[0] != expected_nodes:
            problems.append(f"node count {keys.shape[0]} != {expected_nodes}")
        if source_sha != expected_sha:
            problems.append(f"source SHA-256 {source_sha} != {expected_sha}")
        if symmetry != 1.0:
            problems.append(f"reverse-edge symmetry {symmetry} != 1.0")
        if not block_diagonal:
            problems.append(f"{cross_context} cross-context edges")
        if problems:
            raise GraphError(
                f"{dataset}: published graph structure violated: " + "; ".join(problems)
            )

    coverage, metadata, bundle_path = load_coverage_bundle(
        dataset,
        key_array=keys,
        graph_sha256=source_sha,
        graph_raw_rows=raw_rows,
        graph_edges=edges,
        path=coverage_path,
    )
    if published and int(coverage.sum()) != protocol.PUBLISHED_COVERED_NODES[dataset]:
        raise GraphError(
            f"{dataset}: covered node count {int(coverage.sum())} != "
            f"{protocol.PUBLISHED_COVERED_NODES[dataset]}"
        )
    audit = {
        "dataset": dataset,
        "source_kind": "published" if published else "fixture",
        "source_path": str(path),
        "source_sha256": source_sha,
        "columns": list(columns),
        "raw_rows": raw_rows,
        "self_loop_rows": int(self_loops),
        "duplicate_rows": int(duplicate_rows),
        "unique_edges": int(edges.shape[0]),
        "symmetry_rate": float(symmetry),
        "block_diagonal": bool(block_diagonal),
        "cross_context_edges": int(cross_context),
        "direction": "row_id -> col_id (source -> target); incoming neighbours aggregate",
        "coverage_bundle": bundle_path,
        "coverage_definition_id": metadata.get("definition_id"),
        "covered_nodes": int(coverage.sum()),
        "coverage_fraction": float(coverage.mean()) if coverage.size else None,
        "bundle_path_is_identity": False,
    }
    return PublishedGraph(
        dataset=dataset,
        published=bool(published),
        source_path=str(path),
        source_sha256=source_sha,
        columns=columns,
        raw_rows=raw_rows,
        edges=edges,
        node_keys=keys.copy(),
        coverage=coverage,
        coverage_bundle=bundle_path,
        coverage_metadata=metadata,
        symmetry_rate=float(symmetry),
        block_diagonal=bool(block_diagonal),
        audit=audit,
    )


def graph_from_arrays(
    dataset: str,
    key_array: np.ndarray,
    rows: Sequence[Sequence[int]],
    *,
    coverage: Optional[np.ndarray] = None,
    coverage_metadata: Optional[Mapping[str, Any]] = None,
    source_path: str = "<in-memory fixture>",
    source_sha256: str = "in-memory",
    published: bool = False,
) -> PublishedGraph:
    """Build a fixture graph and a matching in-memory coverage record."""
    import pandas as pd
    import tempfile

    protocol.validate_dataset(dataset)
    keys = np.asarray(key_array, dtype=np.int64)
    context_columns = _context_columns(dataset)
    frame = pd.DataFrame(
        np.asarray(rows, dtype=np.int64),
        columns=list(context_columns) + [ROW_COLUMN, COLUMN_COLUMN],
    )
    with tempfile.TemporaryDirectory(prefix="t007-graph-fixture-") as temporary:
        directory = Path(temporary)
        path = directory / f"{dataset}.parquet"
        frame.to_parquet(path, index=False)
        source_sha = protocol.sha256_file(path)
        edges = _edges_from_rows(dataset, keys, rows)
        mask = (
            np.asarray(coverage, dtype=np.bool_)
            if coverage is not None
            else compute_coverage(keys, edges)
        )
        metadata = {
            "dataset": dataset,
            "definition": (
                "context-qualified non-self endpoint coverage: a node has a "
                "neighbour when it is an endpoint (row_id or col_id) of a graph "
                "row whose row_id != col_id within the same context"
            ),
            "definition_id": protocol.COVERAGE_DEFINITION_ID,
            "key_columns": list(_key_columns(dataset)),
            "nodes": int(keys.shape[0]),
            "provenance": {
                "node_keys_sha256": node_keys_sha256(keys),
                "source_sha256": source_sha,
                "directed_source_rows": int(frame.shape[0]),
                "self_loop_rows": 0,
                "definition": (
                    "context-qualified non-self endpoint coverage: a node has a "
                    "neighbour when it is an endpoint (row_id or col_id) of a "
                    "graph row whose row_id != col_id within the same context"
                ),
                "source_path": "ignored-fixture-path",
            },
        }
        if coverage_metadata:
            metadata.update(dict(coverage_metadata))
        bundle = directory / f"{dataset}-neighbors.npz"
        np.savez(
            bundle,
            mask=mask,
            node_keys=keys,
            metadata=np.array([json.dumps(metadata)]),
        )
        graph = load_published_graph(
            dataset,
            keys,
            graph_path=path,
            coverage_path=bundle,
            published=published,
        )
    graph.source_path = source_path
    graph.source_sha256 = source_sha256
    graph.audit["source_path"] = source_path
    graph.audit["source_sha256"] = source_sha256
    return graph


def _edges_from_rows(
    dataset: str, keys: np.ndarray, rows: Sequence[Sequence[int]]
) -> np.ndarray:
    context_columns = _context_columns(dataset)
    width = len(context_columns)
    index = {
        tuple(int(value) for value in row): position
        for position, row in enumerate(np.asarray(keys, dtype=np.int64).tolist())
    }
    pairs = []
    for row in rows:
        values = [int(value) for value in row]
        context = tuple(values[:width])
        left = index.get(context + (values[width],))
        right = index.get(context + (values[width + 1],))
        if left is None or right is None:
            raise GraphError(f"{dataset}: fixture endpoint does not match a canonical node")
        if left != right:
            pairs.append((left, right))
    return gvs_graph.canonical_edge_array(pairs)


@dataclass
class ShuffledControl:
    """A verified DDS v2 control graph and its per-context audit."""

    dataset: str
    graph_seed: int
    source_edges: np.ndarray
    edges: np.ndarray
    audit: Dict[str, Any]
    cache_path: Optional[str] = None

    @property
    def edge_count(self) -> int:
        return int(self.edges.shape[0])

    def identity_payload(self) -> Dict[str, Any]:
        return {
            "dataset": self.dataset,
            "graph_seed": int(self.graph_seed),
            "algorithm": protocol.DDS_ALGORITHM,
            "algorithm_version": protocol.DDS_VERSION,
            "source_edges_sha256": edge_set_sha256(self.source_edges),
            "edges_sha256": edge_set_sha256(self.edges),
            "edge_count": self.edge_count,
        }

    def identity_id(self) -> str:
        return protocol.content_sha256(self.identity_payload())


def _context_local_edges(
    layout: gvs_graph.ContextLayout, edges: np.ndarray, context: Tuple[int, ...]
) -> List[Tuple[int, int]]:
    positions = layout.edge_indices[context]
    inverse = {
        int(value): position
        for position, value in enumerate(layout.node_indices[context].tolist())
    }
    local = []
    for source, target in edges[positions].tolist():
        local.append((inverse[int(source)], inverse[int(target)]))
    return local


def _degree_preserved(local_source: Sequence[Tuple[int, int]],
                      local_result: Sequence[Tuple[int, int]],
                      node_count: int) -> bool:
    if not local_source and not local_result:
        return True
    source_in = np.bincount([b for _, b in local_source], minlength=node_count)
    result_in = np.bincount([b for _, b in local_result], minlength=node_count)
    source_out = np.bincount([a for a, _ in local_source], minlength=node_count)
    result_out = np.bincount([a for a, _ in local_result], minlength=node_count)
    return bool(
        np.array_equal(source_in, result_in) and np.array_equal(source_out, result_out)
    )


def _control_cache_path(cache_dir: Path, dataset: str, graph_seed: int, identity: str) -> Path:
    return cache_dir / f"{dataset}-dds-{protocol.DDS_VERSION}-g{graph_seed}-{identity[:16]}.npz"


def build_shuffled_control(
    graph: PublishedGraph,
    graph_seed: int,
    *,
    cache_dir: Optional[Path] = None,
) -> ShuffledControl:
    """Build (or reuse) one DDS v2 control for the published edge set."""
    if int(graph_seed) not in protocol.SHUFFLE_SEEDS:
        raise ControlError(
            f"graph seed {graph_seed!r} is outside {list(protocol.SHUFFLE_SEEDS)}"
        )
    source = gvs_graph.canonical_edge_array(graph.edges)
    layout = gvs_graph.context_layout(graph.node_keys, source)
    identity_payload = {
        "dataset": graph.dataset,
        "source_edges_sha256": edge_set_sha256(source),
        "node_keys_sha256": node_keys_sha256(graph.node_keys),
        "algorithm": protocol.DDS_ALGORITHM,
        "algorithm_version": protocol.DDS_VERSION,
        "graph_seed": int(graph_seed),
    }
    identity = protocol.content_sha256(identity_payload)
    cache_path = (
        _control_cache_path(Path(cache_dir), graph.dataset, int(graph_seed), identity)
        if cache_dir is not None
        else None
    )
    if cache_path is not None and cache_path.is_file():
        try:
            with np.load(cache_path, allow_pickle=False) as saved:
                edges = saved["edges"]
                audit = json.loads(str(saved["audit"].reshape(-1)[0]))
            if audit["identity"] != identity_payload or audit["identity_id"] != identity:
                raise ValueError("cache identity differs")
            if edges.dtype != np.int64 or edges.shape != source.shape:
                raise ValueError("invalid edge array")
            if edges.size and (edges.min() < 0 or edges.max() >= len(graph.node_keys)):
                raise ValueError("endpoint outside canonical nodes")
            if not np.array_equal(edges, gvs_graph.canonical_edge_array(edges)):
                raise ValueError("edge set is unordered or has duplicate edges")
            if np.any(edges[:, 0] == edges[:, 1]):
                raise ValueError("self-loop in control")
            if audit["result_edges_sha256"] != edge_set_sha256(edges):
                raise ValueError("result edge digest differs")
            for key, value in {
                **identity_payload,
                "seed_derivation": "PCG64(SeedSequence([graph_seed, context_id...]))",
                "accept_factor": protocol.DDS_ACCEPT_FACTOR,
                "attempt_limit_factor": protocol.DDS_ATTEMPT_LIMIT_FACTOR,
                "proposal_batch_size": protocol.DDS_PROPOSAL_BATCH,
                "source_edges_unchanged": False,
                "model_rng_consumed": False,
                "shared_across_alpha_seed_repeat": True,
            }.items():
                if audit.get(key) != value:
                    raise ValueError(f"control audit differs in {key}")
            result_layout = gvs_graph.context_layout(graph.node_keys, edges)
            entries = audit["contexts"]
            if len(entries) != len(layout.contexts):
                raise ValueError("context audit is incomplete")
            for ordinal, (context, entry) in enumerate(zip(layout.contexts, entries)):
                original = _context_local_edges(layout, source, context)
                result = _context_local_edges(result_layout, edges, context)
                nodes = len(layout.node_indices[context])
                count = len(original)
                changed = len(set(original) - set(result))
                expected = {
                    "context": list(context), "ordinal": ordinal, "nodes": nodes,
                    "edge_count": count, "empty": count == 0,
                    "in_degree_preserved": True, "out_degree_preserved": True,
                    "changed_edges": changed,
                }
                if (not _degree_preserved(original, result, nodes)
                    or any(entry.get(key) != value for key, value in expected.items())
                    or (count and (
                        not changed
                        or entry["accepted"] != protocol.DDS_ACCEPT_FACTOR * count
                        or not entry["accepted"] <= entry["attempts"] <= protocol.DDS_ATTEMPT_LIMIT_FACTOR * count
                    ))
                ):
                    raise ValueError(f"invalid control structure or audit in context {list(context)}")
            totals = {
                "contexts": len(entries),
                "nonempty_contexts": sum(not entry["empty"] for entry in entries),
                "empty_contexts": sum(entry["empty"] for entry in entries),
                "edges": len(edges),
                "changed_edges": sum(entry["changed_edges"] for entry in entries),
            }
            if audit.get("totals") != totals:
                raise ValueError("control audit totals differ")
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, gvs_graph.GraphError) as exc:
            raise ControlError(
                f"invalid cached control {cache_path.name}: {exc}",
                {"cache": str(cache_path), "graph_seed": int(graph_seed)},
            ) from exc
        return ShuffledControl(
            dataset=graph.dataset,
            graph_seed=int(graph_seed),
            source_edges=source,
            edges=edges,
            audit=audit,
            cache_path=str(cache_path),
        )

    result_blocks: List[np.ndarray] = []
    contexts: List[Dict[str, Any]] = []
    for ordinal, context in enumerate(layout.contexts):
        node_indices = layout.node_indices[context]
        local = _context_local_edges(layout, source, context)
        if not local:
            contexts.append(
                {
                    "context": list(context),
                    "ordinal": ordinal,
                    "nodes": int(node_indices.shape[0]),
                    "edge_count": 0,
                    "empty": True,
                    "in_degree_preserved": True,
                    "out_degree_preserved": True,
                    "changed_edges": 0,
                }
            )
            continue
        try:
            result = gvs_shuffle.swap_context_edges(
                local,
                seed_sequence=[int(graph_seed), *context],
                accept_factor=protocol.DDS_ACCEPT_FACTOR,
                attempt_factor=protocol.DDS_ATTEMPT_LIMIT_FACTOR,
                context=context,
            )
        except gvs_shuffle.ShuffleError as exc:
            raise ControlError(
                f"{graph.dataset}: DDS v2 control {graph_seed} failed in context "
                f"{list(context)}: {exc}",
                {"context": list(context), "diagnostics": exc.diagnostics},
            ) from exc
        local_result = [(int(a), int(b)) for a, b in result["result_edges"].tolist()]
        if not _degree_preserved(local, local_result, int(node_indices.shape[0])):
            raise ControlError(
                f"{graph.dataset}: control {graph_seed} changed degrees in context "
                f"{list(context)}"
            )
        if set(local_result) == set(local):
            raise ControlError(
                f"{graph.dataset}: nonempty context {list(context)} was not changed"
            )
        contexts.append(
            {
                "context": list(context),
                "ordinal": ordinal,
                "nodes": int(node_indices.shape[0]),
                "edge_count": int(result["edge_count"]),
                "empty": False,
                "attempts": int(result["attempts"]),
                "accepted": int(result["accepted"]),
                "in_degree_preserved": True,
                "out_degree_preserved": True,
                "changed_edges": int(len(set(local) - set(local_result))),
            }
        )
        mapped = node_indices[np.asarray(local_result, dtype=np.int64).reshape(-1)].reshape(-1, 2)
        result_blocks.append(mapped)
    edges = (
        gvs_graph.canonical_edge_array(np.concatenate(result_blocks, axis=0))
        if result_blocks
        else np.zeros((0, 2), dtype=np.int64)
    )
    if edges.shape[0] != source.shape[0]:
        raise ControlError(
            f"{graph.dataset}: control edge count {edges.shape[0]} != source {source.shape[0]}"
        )
    if edges.size and bool((edges[:, 0] == edges[:, 1]).any()):
        raise ControlError(f"{graph.dataset}: control {graph_seed} contains a self-loop")
    if edges.shape[0] != np.unique(edges, axis=0).shape[0]:
        raise ControlError(f"{graph.dataset}: control {graph_seed} contains a duplicate edge")
    if not _degree_preserved(
        [(int(a), int(b)) for a, b in source.tolist()],
        [(int(a), int(b)) for a, b in edges.tolist()],
        int(graph.node_keys.shape[0]),
    ):
        raise ControlError(f"{graph.dataset}: control {graph_seed} changed a global degree")
    for context, entry in zip(layout.contexts, contexts):
        members = set(int(v) for v in layout.node_indices[context].tolist())
        for a, b in edges.tolist():
            if int(a) in members or int(b) in members:
                if int(a) not in members or int(b) not in members:
                    raise ControlError(
                        f"{graph.dataset}: control {graph_seed} crosses context {list(context)}"
                    )
    audit = {
        "identity": identity_payload,
        "identity_id": identity,
        "dataset": graph.dataset,
        "graph_seed": int(graph_seed),
        "algorithm": protocol.DDS_ALGORITHM,
        "algorithm_version": protocol.DDS_VERSION,
        "seed_derivation": "PCG64(SeedSequence([graph_seed, context_id...]))",
        "accept_factor": protocol.DDS_ACCEPT_FACTOR,
        "attempt_limit_factor": protocol.DDS_ATTEMPT_LIMIT_FACTOR,
        "proposal_batch_size": protocol.DDS_PROPOSAL_BATCH,
        "contexts": contexts,
        "totals": {
            "contexts": len(contexts),
            "nonempty_contexts": sum(1 for entry in contexts if not entry["empty"]),
            "empty_contexts": sum(1 for entry in contexts if entry["empty"]),
            "edges": int(edges.shape[0]),
            "changed_edges": int(sum(entry["changed_edges"] for entry in contexts)),
        },
        "source_edges_sha256": edge_set_sha256(source),
        "result_edges_sha256": edge_set_sha256(edges),
        "node_keys_sha256": node_keys_sha256(graph.node_keys),
        "source_edges_unchanged": False,
        "model_rng_consumed": False,
        "shared_across_alpha_seed_repeat": True,
    }
    if edges.shape[0] and np.array_equal(edges, source):
        raise ControlError(f"{graph.dataset}: control {graph_seed} equals the source graph")
    control = ShuffledControl(
        dataset=graph.dataset,
        graph_seed=int(graph_seed),
        source_edges=source,
        edges=edges,
        audit=audit,
        cache_path=str(cache_path) if cache_path is not None else None,
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache_path.with_name(f".{cache_path.name}.{uuid.uuid4().hex}.tmp")
        with open(temporary, "wb") as handle:
            np.savez(handle, edges=edges, audit=np.array([json.dumps(audit)]))
        temporary.replace(cache_path)
    return control


def assert_distinct_controls(controls: Sequence[ShuffledControl]) -> None:
    """Reject duplicate control edge sets for one granularity."""
    hashes: Dict[str, int] = {}
    for control in controls:
        digest = edge_set_sha256(control.edges)
        if digest in hashes:
            raise ControlError(
                f"{control.dataset}: graph seeds {hashes[digest]} and "
                f"{control.graph_seed} produced duplicate control edge sets"
            )
        hashes[digest] = control.graph_seed
