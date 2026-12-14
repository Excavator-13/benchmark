"""T008 EvolveGCN-H 图加载、覆盖掩码冻结与三种控制图构建模块。

本模块支持 ``r0``、``region``、``r1`` 三粒度的源图 Parquet 与合成 fixture 图加载，并实现：
1. 源图完整性校验：禁用任何独立的边权/频率列、禁止自环源边、禁止未匹配或非法端点；
2. 发布规范校验：验证 ``r0``（60804）、``region``（218840）、``r1``（200736）无自环对称有向边，
   且每条边严格落在同一上下文块内；
3. 覆盖掩码冻结：始终基于**真实发布源图**的非自环邻居集合计算 ``has_nonself_neighbor``
   布尔掩码与节点覆盖数（发布预期：``r0=314``、``region=2185``、``r1=3756``），并在
   ``real`` / ``no_edge`` / ``shuffled`` 三模式下保持冻结一致；
4. 三种 ``graph_mode`` 构建：
   - ``real``：使用规范升序排列后的真实发布非自环有向边集；
   - ``no_edge``：使用空 ``[2, 0]`` 非自环边集（仅保留层内自适应自环归一化的消息特征）；
   - ``shuffled``：执行上下文内 ``dds-v2`` 保入/出度双边端点交换（``10*E_ctx`` /
     ``500*E_ctx``，``PCG64(SeedSequence([shuffle_seed, *context]))``），保留入度与出度分布
     与上下文隔离性并拒绝未改变原图的乱序结果；
5. 运行目录边集持久化与加载（``source_edges.npy``、``exec_edges.npy``、``has_nonself_neighbor.npy``
   与 ``graph_identity.json``），支持脱机测试报告审计与 ``summarize-shuffled``。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from benchmark.nograph_baseline import coverage as p01_coverage
from benchmark.nograph_baseline import data as p01_data
from benchmark.nograph_baseline import protocol as p01

from . import artifacts
from . import protocol
from .data import DemandDataAdapter

EDGE_COLUMNS = ("row_id", "col_id")
BENIGN_INDEX_COLUMNS = ("__index_level_0__", "index")


class GraphError(ValueError):
    """当源图或控制图违反协议规范、自环规则或置乱预算时抛出。"""

    def __init__(self, message: str, diagnostics: Optional[Mapping[str, Any]] = None):
        super().__init__(message)
        self.diagnostics = dict(diagnostics or {})


@dataclass(frozen=True)
class SourceGraph:
    """经过规范顺序对齐与完整校验的真实源图（无自环有向边集）。"""

    data_name: str
    node_keys: np.ndarray  # [N, K] int64
    key_columns: Tuple[str, ...]
    edges: np.ndarray  # [E, 2] int64 canonical ascending (src_idx, dst_idx)
    source_path: str
    source_sha256: str
    source_kind: str
    has_nonself_neighbor: np.ndarray  # [N] bool
    context_layout: Dict[Tuple[int, ...], Dict[str, Any]]
    raw_row_count: int
    symmetry_rate: float

    @property
    def node_count(self) -> int:
        return int(self.node_keys.shape[0])

    @property
    def edge_count(self) -> int:
        return int(self.edges.shape[0])

    @property
    def covered_node_count(self) -> int:
        return int(self.has_nonself_neighbor.sum())

    @property
    def uncovered_node_count(self) -> int:
        return int(self.node_count - self.covered_node_count)

    @property
    def source_edges_sha256(self) -> str:
        return edge_set_sha256(self.edges)

    @property
    def coverage_sha256(self) -> str:
        return coverage_mask_sha256(self.has_nonself_neighbor)

    def coverage_metadata(self) -> Dict[str, Any]:
        return {
            "definition_id": p01_coverage.COVERAGE_DEFINITION_ID,
            "definition": p01_coverage.COVERAGE_DEFINITION,
            "source_origin": "published_source_graph",
            "node_count": self.node_count,
            "covered_nodes": self.covered_node_count,
            "uncovered_nodes": self.uncovered_node_count,
            "coverage_rate": float(self.covered_node_count / self.node_count),
            "coverage_sha256": self.coverage_sha256,
            "source_edges_sha256": self.source_edges_sha256,
        }

    def source_identity(self) -> Dict[str, Any]:
        return {
            "dataset": self.data_name,
            "key_columns": list(self.key_columns),
            "nodes": self.node_count,
            "source_edge_count": self.edge_count,
            "raw_row_count": self.raw_row_count,
            "symmetry_rate": float(self.symmetry_rate),
            "source_edges_sha256": self.source_edges_sha256,
            "coverage_sha256": self.coverage_sha256,
            "covered_nodes": self.covered_node_count,
            "uncovered_nodes": self.uncovered_node_count,
            "source_path": self.source_path,
            "source_sha256": self.source_sha256,
            "source_kind": self.source_kind,
            "context_count": len(self.context_layout),
        }


@dataclass(frozen=True)
class ExecutionGraph:
    """提供给训练/评估引擎执行的控制图对象及完整溯源审计信息。"""

    data_name: str
    graph_mode: str
    shuffle_seed: Optional[int]
    source_graph: SourceGraph
    exec_edges: np.ndarray  # [E_exec, 2] int64 canonical ascending (src_idx, dst_idx)
    audit: Dict[str, Any]

    @property
    def node_count(self) -> int:
        return self.source_graph.node_count

    @property
    def exec_edge_count(self) -> int:
        return int(self.exec_edges.shape[0])

    @property
    def source_edges_sha256(self) -> str:
        return self.source_graph.source_edges_sha256

    @property
    def exec_edges_sha256(self) -> str:
        return edge_set_sha256(self.exec_edges)

    @property
    def has_nonself_neighbor(self) -> np.ndarray:
        return self.source_graph.has_nonself_neighbor

    @property
    def coverage_sha256(self) -> str:
        return self.source_graph.coverage_sha256

    def edge_index_array(self) -> np.ndarray:
        """返回适配 PyG 图卷积的 ``[2, E_exec]`` int64 邻接下标。"""
        if self.exec_edges.shape[0] == 0:
            return np.zeros((2, 0), dtype=np.int64)
        return np.ascontiguousarray(self.exec_edges.T, dtype=np.int64)

    def provenance(self) -> Dict[str, Any]:
        return {
            "dataset": self.data_name,
            "graph_mode": self.graph_mode,
            "shuffle_seed": self.shuffle_seed,
            "source_edge_count": self.source_graph.edge_count,
            "exec_edge_count": self.exec_edge_count,
            "source_edges_sha256": self.source_edges_sha256,
            "exec_edges_sha256": self.exec_edges_sha256,
            "coverage_sha256": self.coverage_sha256,
            "coverage": self.source_graph.coverage_metadata(),
            "source": self.source_graph.source_identity(),
            "audit": dict(self.audit),
        }


def canonical_edge_array(edges: np.ndarray) -> np.ndarray:
    """将 ``[E, 2]`` 有向边集规范化为无重复、升序 ``int64`` 连续数组。"""
    arr = np.asarray(edges, dtype=np.int64)
    if arr.size == 0:
        return np.zeros((0, 2), dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise GraphError(f"edges must have shape [E, 2], got {arr.shape}")
    order = np.lexsort((arr[:, 1], arr[:, 0]))
    sorted_arr = np.ascontiguousarray(arr[order], dtype=np.int64)
    if sorted_arr.shape[0] > 1:
        duplicate_mask = np.all(sorted_arr[1:] == sorted_arr[:-1], axis=1)
        if np.any(duplicate_mask):
            raise GraphError("edge set contains duplicate directed edges")
    return sorted_arr


def edge_set_sha256(edges: np.ndarray) -> str:
    canonical = canonical_edge_array(edges)
    digest = hashlib.sha256()
    digest.update(b"edges-int64-le:")
    digest.update(str(tuple(canonical.shape)).encode("ascii"))
    digest.update(b"\0")
    digest.update(np.ascontiguousarray(canonical.astype("<i8")).tobytes(order="C"))
    return digest.hexdigest()


def coverage_mask_sha256(mask: np.ndarray) -> str:
    arr = np.ascontiguousarray(np.asarray(mask, dtype=np.bool_))
    digest = hashlib.sha256()
    digest.update(b"coverage-bool:")
    digest.update(str(tuple(arr.shape)).encode("ascii"))
    digest.update(b"\0")
    digest.update(arr.astype(np.uint8).tobytes(order="C"))
    return digest.hexdigest()


def compute_nonself_neighbor_mask(node_count: int, edges: np.ndarray) -> np.ndarray:
    """依据源图非自环边计算每个节点是否具有至少一个非自环入邻或出邻。"""
    mask = np.zeros(int(node_count), dtype=np.bool_)
    if edges.shape[0] > 0:
        mask[edges[:, 0]] = True
        mask[edges[:, 1]] = True
    return np.ascontiguousarray(mask, dtype=np.bool_)


def _compute_symmetry_rate(edges: np.ndarray) -> float:
    if edges.shape[0] == 0:
        return 1.0
    edge_pairs = set(map(tuple, edges.tolist()))
    symmetric = sum(1 for src, dst in edge_pairs if (dst, src) in edge_pairs)
    return float(symmetric / len(edge_pairs))


def _build_context_layout(
    node_keys: np.ndarray, edges: np.ndarray
) -> Dict[Tuple[int, ...], Dict[str, Any]]:
    """按节点键中的上下文部分划分节点与校验同上下文块隔离性。"""
    context_map: Dict[Tuple[int, ...], List[int]] = {}
    node_to_ctx: List[Tuple[int, ...]] = []
    for idx in range(node_keys.shape[0]):
        ctx = tuple(int(v) for v in node_keys[idx, :-1].tolist())
        node_to_ctx.append(ctx)
        context_map.setdefault(ctx, []).append(idx)

    edge_indices_by_ctx: Dict[Tuple[int, ...], List[int]] = {ctx: [] for ctx in context_map}
    for edge_pos in range(edges.shape[0]):
        src = int(edges[edge_pos, 0])
        dst = int(edges[edge_pos, 1])
        src_ctx = node_to_ctx[src]
        dst_ctx = node_to_ctx[dst]
        if src_ctx != dst_ctx:
            raise GraphError(
                f"edge ({src}, {dst}) crosses context boundary {src_ctx} -> {dst_ctx}"
            )
        edge_indices_by_ctx[src_ctx].append(edge_pos)

    layout: Dict[Tuple[int, ...], Dict[str, Any]] = {}
    for ctx in sorted(context_map):
        layout[ctx] = {
            "node_indices": np.asarray(context_map[ctx], dtype=np.int64),
            "edge_indices": np.asarray(edge_indices_by_ctx[ctx], dtype=np.int64),
        }
    return layout


def _validate_graph_columns(data_name: str, columns: Sequence[str]) -> Tuple[str, ...]:
    ctx_cols = tuple(p01.context_columns(data_name, allow_r1=True))
    expected_required = set(ctx_cols) | set(EDGE_COLUMNS)
    present = list(columns)
    for col in present:
        lower = str(col).lower()
        if "weight" in lower or "frequenc" in lower:
            raise GraphError(
                f"{data_name}: graph table contains forbidden weight/frequency column {col!r}"
            )
    missing = sorted(expected_required - set(present))
    if missing:
        raise GraphError(
            f"{data_name}: graph table is missing required columns {missing}"
        )
    allowed = expected_required | set(BENIGN_INDEX_COLUMNS)
    unknown = sorted(set(present) - allowed)
    if unknown:
        raise GraphError(
            f"{data_name}: graph table contains unexpected columns {unknown}"
        )
    return ctx_cols


def _edges_from_table(
    data: DemandDataAdapter,
    frame: pd.DataFrame,
    *,
    source_path: str,
    source_sha256: str,
    source_kind: str,
) -> SourceGraph:
    ctx_cols = _validate_graph_columns(data.dataset, list(frame.columns))
    raw_row_count = int(len(frame))

    # 建立 (ctx..., skill_id) 到节点下标的精确查找表
    node_lookup: Dict[Tuple[int, ...], int] = {
        tuple(int(v) for v in row): idx
        for idx, row in enumerate(data.node_keys.tolist())
    }
    ctx_len = len(ctx_cols)
    ctx_values = frame[list(ctx_cols)].to_numpy(dtype=np.int64, copy=False)
    row_skills = frame["row_id"].to_numpy(dtype=np.int64, copy=False)
    col_skills = frame["col_id"].to_numpy(dtype=np.int64, copy=False)

    pairs = np.empty((raw_row_count, 2), dtype=np.int64)
    for i in range(raw_row_count):
        ctx_tuple = tuple(int(v) for v in ctx_values[i].tolist())
        src_key = ctx_tuple + (int(row_skills[i]),)
        dst_key = ctx_tuple + (int(col_skills[i]),)
        src_idx = node_lookup.get(src_key)
        dst_idx = node_lookup.get(dst_key)
        if src_idx is None or dst_idx is None:
            raise GraphError(
                f"{data.dataset}: edge row {i} references unknown endpoint key {src_key} -> {dst_key}"
            )
        if src_idx == dst_idx:
            raise GraphError(
                f"{data.dataset}: source graph contains forbidden self-loop at node {src_idx} ({src_key})"
            )
        pairs[i, 0] = src_idx
        pairs[i, 1] = dst_idx

    canonical = canonical_edge_array(pairs)
    layout = _build_context_layout(data.node_keys, canonical)
    coverage_mask = compute_nonself_neighbor_mask(data.node_count, canonical)
    sym_rate = _compute_symmetry_rate(canonical)

    return SourceGraph(
        data_name=data.dataset,
        node_keys=data.node_keys.copy(),
        key_columns=data.key_columns,
        edges=canonical,
        source_path=source_path,
        source_sha256=source_sha256,
        source_kind=source_kind,
        has_nonself_neighbor=coverage_mask,
        context_layout=layout,
        raw_row_count=raw_row_count,
        symmetry_rate=sym_rate,
    )


def assert_published_graph(graph: SourceGraph) -> None:
    """对真实发布图执行严格规格断言。"""
    spec = protocol.published_graph_spec(graph.data_name)
    expected_edges = int(spec["unique_edges"])
    expected_covered = int(spec["covered_nodes"])
    if graph.edge_count != expected_edges:
        raise GraphError(
            f"{graph.data_name}: expected {expected_edges} published edges, got {graph.edge_count}"
        )
    if graph.raw_row_count != expected_edges:
        raise GraphError(
            f"{graph.data_name}: raw_row_count {graph.raw_row_count} != published edge count {expected_edges}"
        )
    if graph.covered_node_count != expected_covered:
        raise GraphError(
            f"{graph.data_name}: expected {expected_covered} covered nodes, "
            f"got {graph.covered_node_count}"
        )
    if abs(graph.symmetry_rate - 1.0) > 1e-12:
        raise GraphError(
            f"{graph.data_name}: published graph symmetry_rate {graph.symmetry_rate} != 1.0"
        )


def load_source_graph(
    data: DemandDataAdapter,
    *,
    graph_path: Optional[Path] = None,
    require_published_shape: Optional[bool] = None,
) -> SourceGraph:
    """加载并校验 ``r0``/``region``/``r1`` 真实图 Parquet 文件。"""
    resolved_path = (
        Path(graph_path)
        if graph_path is not None
        else artifacts.repo_root() / "dataset" / "graph" / f"{data.dataset}.parquet"
    )
    if not resolved_path.is_file():
        raise GraphError(f"source graph Parquet is missing: {resolved_path}")
    frame = pd.read_parquet(resolved_path)
    source = _edges_from_table(
        data,
        frame,
        source_path=str(resolved_path),
        source_sha256=p01_data.sha256_file(resolved_path),
        source_kind="parquet",
    )
    should_check = (
        (graph_path is None and not data.is_fixture)
        if require_published_shape is None
        else bool(require_published_shape)
    )
    if should_check:
        assert_published_graph(source)
    return source


def source_graph_from_edges(
    data: DemandDataAdapter,
    edges: Sequence[Sequence[int]],
    *,
    source_path: str = "<in-memory graph fixture>",
    source_sha256: str = "in-memory-graph",
) -> SourceGraph:
    """从内存节点下标边列表构建并通过全套校验的 SourceGraph（单测 fixture 用）。"""
    arr = np.asarray(edges, dtype=np.int64)
    if arr.size == 0:
        canonical = np.zeros((0, 2), dtype=np.int64)
    else:
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise GraphError(f"fixture edges must have shape [E, 2], got {arr.shape}")
        if np.any(arr < 0) or np.any(arr >= data.node_count):
            raise GraphError(
                f"fixture edges reference node index out of range [0, {data.node_count})"
            )
        if np.any(arr[:, 0] == arr[:, 1]):
            raise GraphError("source graph must not contain self-loops")
        canonical = canonical_edge_array(arr)
    layout = _build_context_layout(data.node_keys, canonical)
    coverage_mask = compute_nonself_neighbor_mask(data.node_count, canonical)
    return SourceGraph(
        data_name=data.dataset,
        node_keys=data.node_keys.copy(),
        key_columns=data.key_columns,
        edges=canonical,
        source_path=source_path,
        source_sha256=source_sha256,
        source_kind="in_memory_fixture",
        has_nonself_neighbor=coverage_mask,
        context_layout=layout,
        raw_row_count=int(canonical.shape[0]),
        symmetry_rate=_compute_symmetry_rate(canonical),
    )


def context_seed_sequence(shuffle_seed: int, context: Sequence[int]) -> List[int]:
    return [int(shuffle_seed), *(int(value) for value in context)]


def _swap_edges_in_context(
    edges: List[Tuple[int, int]],
    *,
    seed_sequence: Sequence[int],
    accept_factor: int = protocol.SHUFFLE_ACCEPT_FACTOR,
    attempt_factor: int = protocol.SHUFFLE_ATTEMPT_LIMIT_FACTOR,
    context: Optional[Sequence[int]] = None,
    proposal_batch_size: int = 4096,
) -> Dict[str, Any]:
    """执行单上下文 ``dds-v2`` 有向双边端点交换（与 GVS v2 语义完全对齐）。"""
    edge_count = len(edges)
    label = f"context {list(context)}" if context is not None else "graph"
    if edge_count == 0:
        return {
            "edge_count": 0,
            "empty": True,
            "target_accepted": 0,
            "attempt_limit": 0,
            "attempts": 0,
            "accepted": 0,
            "rejections": {},
            "unchanged": True,
            "result_edges": np.zeros((0, 2), dtype=np.int64),
        }
    if edge_count < 2:
        raise GraphError(
            f"{label} has a single edge ({edge_count}); no legal endpoint swap exists"
        )
    rng = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence(list(seed_sequence)))
    )
    target_accepted = int(accept_factor * edge_count)
    attempt_limit = int(attempt_factor * edge_count)
    edge_set = set(edges)
    original = set(edges)
    rejections: Counter = Counter()
    attempts = 0
    accepted = 0

    active = sorted({node for edge in edges for node in edge})
    dense_bytes = len(active) ** 2
    if dense_bytes > 16 * 1024 * 1024:
        raise GraphError("active adjacency exceeds the 16 MiB backend bound")
    inverse = {node: idx for idx, node in enumerate(active)}
    adjacency = np.zeros((len(active), len(active)), dtype=np.bool_)
    for a, b in edges:
        adjacency[inverse[a], inverse[b]] = True

    proposals = np.zeros((0, 2), dtype=np.int64)
    cursor = 0
    while accepted < target_accepted and attempts < attempt_limit:
        if cursor == len(proposals):
            proposals = rng.integers(0, edge_count, size=(proposal_batch_size, 2))
            cursor = 0
        attempts += 1
        pair = proposals[cursor]
        cursor += 1
        first_index, second_index = int(pair[0]), int(pair[1])
        if first_index == second_index:
            rejections["same_edge_index"] += 1
            continue
        a, b = edges[first_index]
        c, d = edges[second_index]
        if a == d or c == b:
            rejections["self_loop"] += 1
            continue
        first = (a, d)
        second = (c, b)
        if first == second:
            rejections["coincident_new_edges"] += 1
            continue
        if adjacency[inverse[a], inverse[d]] or adjacency[inverse[c], inverse[b]]:
            rejections["existing_edge"] += 1
            continue
        edge_set.discard((a, b))
        edge_set.discard((c, d))
        edge_set.add(first)
        edge_set.add(second)
        adjacency[inverse[a], inverse[b]] = False
        adjacency[inverse[c], inverse[d]] = False
        adjacency[inverse[a], inverse[d]] = True
        adjacency[inverse[c], inverse[b]] = True
        edges[first_index] = first
        edges[second_index] = second
        accepted += 1

    if accepted < target_accepted:
        raise GraphError(
            f"{label}: attempt budget exhausted: accepted {accepted} of "
            f"{target_accepted} swaps within {attempt_limit} attempts"
        )
    if edge_set == original:
        raise GraphError(
            f"{label}: the final edge set equals the original graph; refusing to "
            "label an unchanged graph as shuffled"
        )
    return {
        "edge_count": edge_count,
        "empty": False,
        "target_accepted": target_accepted,
        "attempt_limit": attempt_limit,
        "attempts": attempts,
        "accepted": accepted,
        "rejections": dict(sorted(rejections.items())),
        "unchanged": False,
        "result_edges": np.asarray(sorted(edge_set), dtype=np.int64),
    }


def _verify_degree_and_locality(source: SourceGraph, shuffled_edges: np.ndarray) -> Dict[str, Any]:
    """验证置乱后边集严格保持节点入度、出度、总边数、无自环、无重复与同上下文隔离。"""
    if shuffled_edges.shape != source.edges.shape:
        raise GraphError(
            f"shuffled edge shape {shuffled_edges.shape} != source {source.edges.shape}"
        )
    if shuffled_edges.shape[0] > 0 and np.any(shuffled_edges[:, 0] == shuffled_edges[:, 1]):
        raise GraphError("shuffled graph introduced a self-loop")
    _build_context_layout(source.node_keys, shuffled_edges)

    n = source.node_count
    src_out = np.bincount(source.edges[:, 0], minlength=n) if source.edge_count else np.zeros(n, dtype=np.int64)
    src_in = np.bincount(source.edges[:, 1], minlength=n) if source.edge_count else np.zeros(n, dtype=np.int64)
    shf_out = np.bincount(shuffled_edges[:, 0], minlength=n) if shuffled_edges.shape[0] else np.zeros(n, dtype=np.int64)
    shf_in = np.bincount(shuffled_edges[:, 1], minlength=n) if shuffled_edges.shape[0] else np.zeros(n, dtype=np.int64)
    if not (np.array_equal(src_out, shf_out) and np.array_equal(src_in, shf_in)):
        raise GraphError("shuffled graph failed exact in-degree and out-degree preservation")

    source_set = set(map(tuple, source.edges.tolist()))
    shuffled_set = set(map(tuple, shuffled_edges.tolist()))
    changed = len(source_set.symmetric_difference(shuffled_set))
    if source.edge_count > 0 and source_set == shuffled_set:
        raise GraphError("shuffled graph is identical to source graph")
    return {
        "in_degree_preserved": True,
        "out_degree_preserved": True,
        "edge_count_preserved": True,
        "self_loops": 0,
        "context_isolation_verified": True,
        "symmetric_difference_edges": changed,
        "intersection_edges": len(source_set & shuffled_set),
    }


def _shuffle_source_graph(source: SourceGraph, shuffle_seed: int) -> Tuple[np.ndarray, Dict[str, Any]]:
    started = time.perf_counter()
    if source.edge_count == 0:
        raise GraphError(
            f"{source.data_name}: cannot build a shuffled control on an empty graph"
        )
    result_blocks: List[np.ndarray] = []
    context_audits: List[Dict[str, Any]] = []
    total_attempts = 0
    total_accepted = 0

    for ctx, block in source.context_layout.items():
        node_indices = block["node_indices"]
        positions = block["edge_indices"]
        if positions.size == 0:
            local_edges: List[Tuple[int, int]] = []
        else:
            local = source.edges[positions]
            inverse = {int(value): index for index, value in enumerate(node_indices.tolist())}
            local_edges = [
                (inverse[int(s)], inverse[int(d)]) for s, d in local.tolist()
            ]
        original_local = list(local_edges)
        seed_seq = context_seed_sequence(shuffle_seed, ctx)
        res = _swap_edges_in_context(
            local_edges,
            seed_sequence=seed_seq,
            accept_factor=protocol.SHUFFLE_ACCEPT_FACTOR,
            attempt_factor=protocol.SHUFFLE_ATTEMPT_LIMIT_FACTOR,
            context=ctx,
        )
        total_attempts += int(res["attempts"])
        total_accepted += int(res["accepted"])
        if res["empty"]:
            global_edges = np.zeros((0, 2), dtype=np.int64)
            changed = 0
            intersection = 0
        else:
            local_result = res["result_edges"]
            global_edges = np.column_stack(
                [node_indices[local_result[:, 0]], node_indices[local_result[:, 1]]]
            ).astype(np.int64)
            result_blocks.append(global_edges)
            orig_set = set(original_local)
            new_set = set(map(tuple, local_result.tolist()))
            changed = len(orig_set ^ new_set)
            intersection = len(orig_set & new_set)

        context_audits.append(
            {
                "context": list(ctx),
                "seed_sequence": seed_seq,
                "nodes": int(node_indices.shape[0]),
                "edge_count": int(res["edge_count"]),
                "empty": bool(res["empty"]),
                "attempts": int(res["attempts"]),
                "accepted": int(res["accepted"]),
                "target_accepted": int(res["target_accepted"]),
                "rejections": res["rejections"],
                "symmetric_difference_edges": changed,
                "intersection_edges": intersection,
            }
        )

    merged = (
        canonical_edge_array(np.vstack(result_blocks))
        if result_blocks
        else np.zeros((0, 2), dtype=np.int64)
    )
    degree_check = _verify_degree_and_locality(source, merged)
    return merged, {
        "algorithm": protocol.SHUFFLE_ALGORITHM,
        "algorithm_version": protocol.SHUFFLE_VERSION,
        "shuffle_seed": int(shuffle_seed),
        "accept_factor": protocol.SHUFFLE_ACCEPT_FACTOR,
        "attempt_limit_factor": protocol.SHUFFLE_ATTEMPT_LIMIT_FACTOR,
        "total_attempts": total_attempts,
        "total_accepted": total_accepted,
        "elapsed_seconds": float(time.perf_counter() - started),
        "degree_and_locality": degree_check,
        "contexts": context_audits,
    }


def resolve_execution_graph(
    source: SourceGraph,
    *,
    graph_mode: str,
    shuffle_seed: Optional[int] = None,
) -> ExecutionGraph:
    """根据 ``graph_mode`` 与 ``shuffle_seed`` 生成执行图并冻结真实源图覆盖掩码。"""
    protocol.validate_graph_mode(graph_mode)
    validated_shuffle_seed = protocol.validate_shuffle_seed(graph_mode, shuffle_seed)

    if graph_mode == "real":
        exec_edges = source.edges.copy()
        audit: Dict[str, Any] = {
            "graph_mode": "real",
            "self_loop_policy": "added_inside_evolvegcnh_gcnconv",
            "exec_edge_count": int(exec_edges.shape[0]),
            "exec_matches_source": True,
        }
    elif graph_mode == "no_edge":
        exec_edges = np.zeros((0, 2), dtype=np.int64)
        audit = {
            "graph_mode": "no_edge",
            "self_loop_policy": "only_gcnconv_self_loops_kept",
            "exec_edge_count": 0,
            "exec_matches_source": False,
        }
    else:
        assert validated_shuffle_seed is not None
        exec_edges, shuffle_audit = _shuffle_source_graph(source, validated_shuffle_seed)
        audit = {
            "graph_mode": "shuffled",
            "self_loop_policy": "added_inside_evolvegcnh_gcnconv",
            "exec_edge_count": int(exec_edges.shape[0]),
            "exec_matches_source": False,
            "shuffle": shuffle_audit,
        }

    return ExecutionGraph(
        data_name=source.data_name,
        graph_mode=graph_mode,
        shuffle_seed=validated_shuffle_seed,
        source_graph=source,
        exec_edges=exec_edges,
        audit=audit,
    )


def save_graph_artifacts(run_dir: artifacts.RunDirectory, exec_graph: ExecutionGraph) -> Dict[str, Any]:
    """在运行目录持久化源图边、执行边、覆盖掩码及规范图身份信息。"""
    source_path = run_dir.path / protocol.SOURCE_EDGES_FILE
    exec_path = run_dir.path / protocol.EXEC_EDGES_FILE
    coverage_path = run_dir.path / protocol.COVERAGE_MASK_FILE
    compat_edges_path = run_dir.path / protocol.RUN_DIRECTORY_FILES["graph_edges"]
    source_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(source_path, np.ascontiguousarray(exec_graph.source_graph.edges, dtype=np.int64))
    np.save(exec_path, np.ascontiguousarray(exec_graph.exec_edges, dtype=np.int64))
    np.save(compat_edges_path, np.ascontiguousarray(exec_graph.exec_edges, dtype=np.int64))
    np.save(coverage_path, np.ascontiguousarray(exec_graph.has_nonself_neighbor, dtype=np.bool_))
    identity_payload = exec_graph.provenance()
    artifacts.write_json_atomic(run_dir.path / protocol.GRAPH_IDENTITY_FILE, identity_payload)
    return identity_payload


def load_saved_graph_artifacts(run_dir: artifacts.RunDirectory) -> Dict[str, Any]:
    """离线读取运行目录内保存的边集、覆盖掩码与图身份信息并核对哈希一致性。"""
    identity_path = run_dir.path / protocol.GRAPH_IDENTITY_FILE
    source_path = run_dir.path / protocol.SOURCE_EDGES_FILE
    exec_path = run_dir.path / protocol.EXEC_EDGES_FILE
    coverage_path = run_dir.path / protocol.COVERAGE_MASK_FILE
    for required in (identity_path, source_path, exec_path, coverage_path):
        if not required.is_file():
            raise GraphError(f"missing saved graph artifact in {run_dir.path}: {required.name}")

    identity = artifacts.read_json(identity_path)
    source_edges = np.asarray(np.load(source_path, allow_pickle=False), dtype=np.int64)
    exec_edges = np.asarray(np.load(exec_path, allow_pickle=False), dtype=np.int64)
    coverage_mask = np.asarray(np.load(coverage_path, allow_pickle=False), dtype=np.bool_)

    if edge_set_sha256(source_edges) != identity.get("source_edges_sha256"):
        raise GraphError("saved source_edges.npy SHA256 does not match graph_identity.json")
    if edge_set_sha256(exec_edges) != identity.get("exec_edges_sha256"):
        raise GraphError("saved exec_edges.npy SHA256 does not match graph_identity.json")
    if coverage_mask_sha256(coverage_mask) != identity.get("coverage_sha256"):
        raise GraphError("saved has_nonself_neighbor.npy SHA256 does not match graph_identity.json")

    return {
        "identity": identity,
        "source_edges": source_edges,
        "exec_edges": exec_edges,
        "has_nonself_neighbor": coverage_mask,
    }
