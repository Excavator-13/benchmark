"""T012 graph binding: T007 published graph/controls -> T008 execution graphs.

The three branches share the published (real) graph's coverage mask.  Before
unit self-loops are appended, every DDS v2 control is audited for context
locality, per-node in/out degree, swap counts, change in each nonempty context
and pairwise distinctness.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from benchmark.multivariate_time_series.published_graph_comparison import graph as t007_graph
from benchmark.nograph_baseline import data as p01_data

from .. import graph as t008_graph
from . import protocol as ab_protocol


class GraphAuditError(ValueError):
    def __init__(self, message: str, detail: Optional[Mapping[str, Any]] = None):
        super().__init__(message)
        self.detail = dict(detail or {})


LABEL_TO_BRANCH = {"A": ("A", None), "B": ("B", None), "C0": ("C", 0), "C1": ("C", 1), "C2": ("C", 2)}


def _sanitize(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _node_contexts(node_keys: np.ndarray) -> np.ndarray:
    """Context membership = all key columns except the trailing skill_id."""
    keys = np.asarray(node_keys)
    if keys.ndim != 2 or keys.shape[1] < 2:
        raise GraphAuditError("node keys must be [N, >=2]")
    _, inverse = np.unique(keys[:, :-1], axis=0, return_inverse=True)
    return inverse.astype(np.int64)


def _degrees(node_count: int, edges: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    in_degree = np.bincount(arr[:, 1], minlength=node_count).astype(np.int64)
    out_degree = np.bincount(arr[:, 0], minlength=node_count).astype(np.int64)
    return in_degree, out_degree


def _validate_nonself(edges: np.ndarray, node_keys: np.ndarray, *, label: str) -> np.ndarray:
    arr = np.asarray(edges, dtype=np.int64)
    if arr.size == 0:
        return np.zeros((0, 2), dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise GraphAuditError(f"{label}: edges must be [E,2], got {arr.shape}")
    n = int(node_keys.shape[0])
    if np.any(arr < 0) or np.any(arr >= n):
        raise GraphAuditError(f"{label}: edge endpoint out of range")
    if np.any(arr[:, 0] == arr[:, 1]):
        raise GraphAuditError(f"{label}: nonself edge set contains a self-loop")
    canonical = t008_graph.canonical_edge_array(arr)
    if canonical.shape != arr.shape or not np.array_equal(canonical, arr):
        raise GraphAuditError(f"{label}: nonself edges must be unique and canonically sorted")
    contexts = _node_contexts(node_keys)
    cross = contexts[arr[:, 0]] != contexts[arr[:, 1]]
    if bool(np.any(cross)):
        raise GraphAuditError(
            f"{label}: {int(cross.sum())} cross-context edge(s) detected",
            {"sample_edges": arr[cross][:5].tolist()},
        )
    return arr


def _context_summary(node_keys: np.ndarray, edges: np.ndarray) -> List[Dict[str, Any]]:
    contexts = _node_contexts(node_keys)
    out: List[Dict[str, Any]] = []
    for ctx in sorted(set(int(v) for v in contexts.tolist())):
        nodes = np.where(contexts == ctx)[0]
        lookup = {int(v): i for i, v in enumerate(nodes.tolist())}
        local = np.array(
            [[lookup[int(a)], lookup[int(b)]] for a, b in np.asarray(edges).reshape(-1, 2)
             if int(a) in lookup and int(b) in lookup],
            dtype=np.int64,
        ).reshape(-1, 2)
        node_set = set(int(v) for v in nodes.tolist())
        count = 0
        for a, b in np.asarray(edges).reshape(-1, 2):
            if int(a) in node_set and int(b) in node_set:
                count += 1
        out.append(
            {
                "context": ctx,
                "nodes": int(nodes.size),
                "edge_count": int(count),
                "empty": bool(count == 0),
            }
        )
    return out


def _validate_loops(loops: np.ndarray, node_count: int) -> None:
    expected = np.stack([np.arange(node_count), np.arange(node_count)], axis=1).astype(np.int64)
    if not np.array_equal(np.sort(loops, axis=0), expected):
        raise GraphAuditError(
            "explicit self-loop set must contain exactly one unit loop per node "
            f"({node_count} expected, {loops.shape[0]} received)"
        )


def _assemble(
    *,
    grain: str,
    branch: str,
    graph_seed: Optional[int],
    graph_mode: str,
    shuffle_seed: Optional[int],
    source_graph: Any,
    nonself_edges: np.ndarray,
    node_count: int,
    extra_audit: Mapping[str, Any],
) -> Any:
    loops = np.stack([np.arange(node_count), np.arange(node_count)], axis=1).astype(np.int64)
    _validate_loops(loops, node_count)
    if nonself_edges.size:
        all_edges = np.concatenate([nonself_edges, loops], axis=0)
    else:
        all_edges = loops
    all_edges = t008_graph.canonical_edge_array(all_edges)
    if int(all_edges.shape[0]) != int(nonself_edges.shape[0]) + node_count:
        raise GraphAuditError(f"{branch}: duplicate edge while appending unit self-loops")
    in_degree, out_degree = _degrees(node_count, nonself_edges)
    audit = {
        "dataset": grain,
        "branch": branch,
        "graph_seed": graph_seed,
        "graph_mode": graph_mode,
        "shuffle_seed": shuffle_seed,
        "node_count": int(node_count),
        "self_loop_policy": {
            "policy": "explicit_unit_self_loops_added_after_audit",
            "added_by": "T012",
            "one_per_node": True,
            "count": int(node_count),
            "auto_self_loops_in_model": False,
            "adjacency_caching": False,
        },
        "nonself": {
            "edge_count": int(nonself_edges.shape[0]),
            "edges_sha256": t008_graph.edge_set_sha256(nonself_edges),
            "in_degree": in_degree.tolist(),
            "out_degree": out_degree.tolist(),
            "isolated_nodes": int(np.sum((in_degree == 0) & (out_degree == 0))),
        },
        "exec": {
            "edge_count": int(all_edges.shape[0]),
            "edges_sha256": t008_graph.edge_set_sha256(all_edges),
        },
        "audit": _sanitize(dict(extra_audit)),
    }
    exec_graph = t008_graph.ExecutionGraph(
        data_name=grain,
        graph_mode=graph_mode,
        shuffle_seed=shuffle_seed,
        source_graph=source_graph,
        exec_edges=np.ascontiguousarray(all_edges, dtype=np.int64),
        audit=audit,
    )
    return exec_graph


@dataclass
class GraphBundle:
    grain: str
    source_graph: Any  # T008 SourceGraph built from the published nonself edges
    published: Any  # T007 PublishedGraph
    graphs: Dict[str, Any]  # label -> T008 ExecutionGraph
    bindings: Dict[str, Dict[str, Any]]
    audits: Dict[str, Dict[str, Any]]
    coverage: np.ndarray
    node_keys: np.ndarray


def _binding(label: str, graph: Any, published: Any, grain: str) -> Dict[str, Any]:
    audit = graph.audit
    return {
        "label": label,
        "grain": grain,
        "branch": audit["branch"],
        "graph_seed": audit["graph_seed"],
        "graph_mode": graph.graph_mode,
        "shuffle_seed": graph.shuffle_seed,
        "node_count": graph.node_count,
        "source_edges_sha256": graph.source_edges_sha256,
        "nonself_edges_sha256": audit["nonself"]["edges_sha256"],
        "exec_edges_sha256": graph.exec_edges_sha256,
        "coverage_sha256": graph.coverage_sha256,
        "published_identity_sha256": ab_protocol.content_sha256(published.identity_payload()),
        "published_source_sha256": published.source_sha256,
    }


def build_graph_bundle(
    grain: str,
    arrays: Any,
    *,
    graph_path: Optional[Path] = None,
    coverage_path: Optional[Path] = None,
    published: bool = False,
) -> GraphBundle:
    ab_protocol.validate_grain(grain)
    node_keys = np.ascontiguousarray(arrays.node_keys, dtype=np.int64)
    node_count = int(node_keys.shape[0])

    published_graph = t007_graph.load_published_graph(
        grain,
        node_keys,
        graph_path=Path(graph_path) if graph_path else None,
        coverage_path=Path(coverage_path) if coverage_path else None,
        published=bool(published),
    )
    if not np.array_equal(published_graph.node_keys, node_keys):
        raise GraphAuditError("published graph node key order differs from the demand canonical order")
    if published_graph.node_count != node_count:
        raise GraphAuditError("published graph node count differs from demand")
    if not np.array_equal(published_graph.coverage, t007_graph.compute_coverage(node_keys, published_graph.edges)):
        raise GraphAuditError("published graph coverage evidence disagrees with its endpoint mask")

    adapter = SimpleNamespace(
        node_keys=node_keys,
        dataset=grain,
        key_columns=tuple(arrays.key_columns),
        node_count=node_count,
    )
    source_graph = t008_graph.source_graph_from_edges(
        adapter,
        np.asarray(published_graph.edges, dtype=np.int64),
        source_path=str(published_graph.source_path),
        source_sha256=str(published_graph.source_sha256),
    )
    if not np.array_equal(source_graph.has_nonself_neighbor, published_graph.coverage):
        raise GraphAuditError("T008 coverage mask disagrees with T007 verified coverage evidence")
    real_edges = _validate_nonself(np.asarray(published_graph.edges, dtype=np.int64), node_keys, label="real")

    extra_base = {
        "published": {
            "identity": _sanitize(published_graph.identity_payload()),
            "covered_nodes": int(published_graph.covered_nodes),
            "symmetry_rate": float(published_graph.symmetry_rate),
            "block_diagonal": bool(published_graph.block_diagonal),
            "source_sha256": str(published_graph.source_sha256),
            "source_path_is_identity": False,
        },
        "coverage": {
            "covered_nodes": int(np.sum(published_graph.coverage)),
            "uncovered_nodes": int(node_count - np.sum(published_graph.coverage)),
            "coverage_sha256": source_graph.coverage_sha256,
            "mask_matches_published": True,
        },
        "contexts": _context_summary(node_keys, real_edges),
        "nonself_degree_preserved_vs_source": True,
    }

    graphs: Dict[str, Any] = {}
    audits: Dict[str, Dict[str, Any]] = {}
    bindings: Dict[str, Dict[str, Any]] = {}

    graph_a = _assemble(
        grain=grain,
        branch="A",
        graph_seed=None,
        graph_mode="no_edge",
        shuffle_seed=None,
        source_graph=source_graph,
        nonself_edges=np.zeros((0, 2), dtype=np.int64),
        node_count=node_count,
        extra_audit={**extra_base, "edges": "identity_only", "contexts": _context_summary(node_keys, np.zeros((0, 2), dtype=np.int64))},
    )
    graphs["A"] = graph_a
    audits["A"] = graph_a.audit
    bindings["A"] = _binding("A", graph_a, published_graph, grain)

    graph_b = _assemble(
        grain=grain,
        branch="B",
        graph_seed=None,
        graph_mode="real",
        shuffle_seed=None,
        source_graph=source_graph,
        nonself_edges=real_edges,
        node_count=node_count,
        extra_audit=extra_base,
    )
    graphs["B"] = graph_b
    audits["B"] = graph_b.audit
    bindings["B"] = _binding("B", graph_b, published_graph, grain)

    real_in, real_out = _degrees(node_count, real_edges)
    controls: Dict[int, Any] = {}
    for seed in ab_protocol.C_GRAPH_SEEDS:
        try:
            control = t007_graph.build_shuffled_control(published_graph, int(seed))
        except Exception as exc:  # ControlError / ShuffleError carries diagnostics
            raise GraphAuditError(
                f"DDS v2 control seed {seed} failed: {exc}",
                {"graph_seed": int(seed), "diagnostics": _sanitize(getattr(exc, "diagnostics", {}))},
            ) from exc
        controls[int(seed)] = control
        control_edges = _validate_nonself(
            np.asarray(control.edges, dtype=np.int64), node_keys, label=f"C{seed}"
        )
        in_degree, out_degree = _degrees(node_count, control_edges)
        if not np.array_equal(in_degree, real_in) or not np.array_equal(out_degree, real_out):
            raise GraphAuditError(
                f"C{seed}: degree sequence differs from the published graph",
                {"graph_seed": int(seed), "in_degree_preserved": bool(np.array_equal(in_degree, real_in))},
            )
        if control_edges.shape[0] != real_edges.shape[0]:
            raise GraphAuditError(f"C{seed}: edge count differs from the published graph")
        if control_edges.shape[0] == 0 or np.array_equal(control_edges, real_edges):
            raise GraphAuditError(f"C{seed}: control is unchanged from the published graph")
        ctx_after = _context_summary(node_keys, control_edges)
        ctx_before = _context_summary(node_keys, real_edges)
        for before, after in zip(ctx_before, ctx_after):
            if before["context"] != after["context"]:
                raise GraphAuditError(f"C{seed}: context ordering changed")
            if before["empty"] != after["empty"]:
                raise GraphAuditError(
                    f"C{seed}: empty context {before['context']} changed emptiness"
                )
            if not before["empty"] and before["edge_count"] != after["edge_count"]:
                raise GraphAuditError(f"C{seed}: context edge count changed")
        control_audit = _sanitize(control.audit)
        if control_audit.get("source_edges_unchanged") is True:
            raise GraphAuditError(f"C{seed}: shuffle audit reports an unchanged graph")
        change = {
            "algorithm": control_audit.get("algorithm"),
            "algorithm_version": control_audit.get("algorithm_version"),
            "accept_factor": control_audit.get("accept_factor"),
            "attempt_limit_factor": control_audit.get("attempt_limit_factor"),
            "swap": control_audit.get("totals", {}),
            "contexts": control_audit.get("contexts", []),
            "degree_invariant": True,
            "empty_contexts_preserved": True,
            "nonempty_contexts_changed": all(
                (c.get("edge_count", 0) in (0, None)) or int(c.get("changed_edges", 0)) > 0
                for c in control_audit.get("contexts", [])
            ),
            "changed": True,
        }
        if not change["nonempty_contexts_changed"]:
            raise GraphAuditError(f"C{seed}: a nonempty context was not changed by the shuffle")
        graph_c = _assemble(
            grain=grain,
            branch="C",
            graph_seed=int(seed),
            graph_mode="shuffled",
            shuffle_seed=int(seed),
            source_graph=source_graph,
            nonself_edges=control_edges,
            node_count=node_count,
            extra_audit={**extra_base, "shuffle": change, "contexts": ctx_after},
        )
        label = f"C{seed}"
        graphs[label] = graph_c
        audits[label] = graph_c.audit
        bindings[label] = _binding(label, graph_c, published_graph, grain)

    try:
        t007_graph.assert_distinct_controls([controls[s] for s in ab_protocol.C_GRAPH_SEEDS])
    except Exception as exc:
        raise GraphAuditError(f"shuffled controls are not pairwise distinct: {exc}") from exc
    c_hashes = [audits[f"C{s}"]["nonself"]["edges_sha256"] for s in ab_protocol.C_GRAPH_SEEDS]
    if len(set(c_hashes)) != 3:
        raise GraphAuditError("the three C control edge sets are not pairwise distinct")
    for label in ("C0", "C1", "C2"):
        if audits[label]["nonself"]["edges_sha256"] == audits["B"]["nonself"]["edges_sha256"]:
            raise GraphAuditError(f"{label} equals the real graph")
    for label in bindings:
        audits[label]["distinct_non_self_controls"] = True

    return GraphBundle(
        grain=grain,
        source_graph=source_graph,
        published=published_graph,
        graphs=graphs,
        bindings=bindings,
        audits=audits,
        coverage=np.ascontiguousarray(published_graph.coverage, dtype=np.bool_),
        node_keys=node_keys,
    )


def save_graph_bundle(delivery_dir: Path, bundle: GraphBundle, *, fit_identity: Mapping[str, Any]) -> Dict[str, Any]:
    """Persist graph edges/coverage/audits and a single binding manifest."""
    import json

    root = Path(delivery_dir) / "graphs"
    root.mkdir(parents=True, exist_ok=True)
    manifest_bindings: Dict[str, Any] = {}
    for label, graph in bundle.graphs.items():
        target = root / label
        target.mkdir(parents=True, exist_ok=True)
        np.save(target / "exec_edges.npy", np.asarray(graph.exec_edges, dtype=np.int64))
        np.save(target / "nonself_edges.npy", _nonself(graph))
        np.save(target / "coverage.npy", np.asarray(bundle.coverage, dtype=np.bool_))
        (target / "audit.json").write_text(
            json.dumps(graph.audit, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        manifest_bindings[label] = bundle.bindings[label]
    manifest = {
        "scientific_version": ab_protocol.SCIENTIFIC_VERSION,
        "grain": bundle.grain,
        "node_count": int(bundle.coverage.shape[0]),
        "node_keys_sha256": p01_data.node_keys_sha256(bundle.node_keys),
        "data_identity_sha256": fit_identity.get("science_sha256"),
        "node_keys": bundle.node_keys.tolist() if bundle.node_keys.shape[0] <= 64 else None,
        "bindings": manifest_bindings,
        "branch_count": len(bundle.bindings),
    }
    (Path(delivery_dir) / ab_protocol.DELIVERY_FILES["graphs"]).write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def _nonself(graph: Any) -> np.ndarray:
    n = graph.node_count
    edges = np.asarray(graph.exec_edges, dtype=np.int64)
    mask = edges[:, 0] != edges[:, 1]
    return np.ascontiguousarray(edges[mask])


def load_graph_manifest(delivery_dir: Path) -> Dict[str, Any]:
    import json

    path = Path(delivery_dir) / ab_protocol.DELIVERY_FILES["graphs"]
    if not path.is_file():
        raise GraphAuditError(f"graph manifest is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_execution_graph(
    delivery_dir: Path,
    *,
    grain: str,
    label: str,
    arrays: Any,
) -> Tuple[Any, Dict[str, Any]]:
    """Rebuild one branch's T008 execution graph from the saved delivery files."""
    manifest = load_graph_manifest(delivery_dir)
    if manifest.get("grain") != grain:
        raise GraphAuditError("graph manifest grain differs from the requested grain")
    bindings = manifest.get("bindings") or {}
    if label not in bindings:
        raise GraphAuditError(f"graph label {label} is not in the delivery manifest")
    binding = dict(bindings[label])
    if binding.get("node_count") != int(arrays.node_count):
        raise GraphAuditError("graph binding node count differs from the demand node count")
    if manifest.get("node_keys_sha256") != p01_data.node_keys_sha256(arrays.node_keys):
        raise GraphAuditError("graph manifest node key hash differs from the demand keys")
    # The real (published) non-self edge set is stored with branch B.
    real_edges = np.load(
        Path(delivery_dir) / "graphs" / "B" / "nonself_edges.npy", allow_pickle=False
    ).astype(np.int64)
    adapter = SimpleNamespace(
        node_keys=arrays.node_keys,
        dataset=grain,
        key_columns=tuple(arrays.key_columns),
        node_count=int(arrays.node_count),
    )
    source_graph = t008_graph.source_graph_from_edges(
        adapter,
        real_edges,
        source_path=str(manifest.get("source_path", "<delivery-graph>")),
        source_sha256=str(manifest.get("source_sha256", "delivery-graph")),
    )
    coverage = np.load(
        Path(delivery_dir) / "graphs" / label / "coverage.npy", allow_pickle=False
    ).astype(np.bool_)
    if not np.array_equal(coverage, source_graph.has_nonself_neighbor):
        raise GraphAuditError("saved coverage mask disagrees with the source edge endpoint mask")
    if source_graph.coverage_sha256 != binding.get("coverage_sha256"):
        raise GraphAuditError("saved coverage hash disagrees with the graph binding")
    if source_graph.source_edges_sha256 != binding.get("source_edges_sha256"):
        raise GraphAuditError("saved source edge hash disagrees with the graph binding")
    exec_graph = rebuild_exec_graph_from_disk(delivery_dir, label, binding, source_graph, grain)
    audit = exec_graph.audit or {}
    if (audit.get("nonself") or {}).get("edges_sha256") != binding.get("nonself_edges_sha256"):
        raise GraphAuditError("saved non-self edge hash disagrees with the graph binding")
    return exec_graph, binding


def rebuild_exec_graph_from_disk(delivery_dir: Path, label: str, binding: Mapping[str, Any], source_graph: Any, grain: str) -> Any:
    """Load one branch's saved edge set and verify its hashes against the manifest."""
    root = Path(delivery_dir) / "graphs" / label
    edges = np.load(root / "exec_edges.npy", allow_pickle=False).astype(np.int64)
    if t008_graph.edge_set_sha256(edges) != binding["exec_edges_sha256"]:
        raise GraphAuditError(f"{label}: saved execution edges do not match the manifest hash")
    import json

    audit = json.loads((root / "audit.json").read_text(encoding="utf-8"))
    return t008_graph.ExecutionGraph(
        data_name=grain,
        graph_mode=str(binding["graph_mode"]),
        shuffle_seed=binding.get("shuffle_seed"),
        source_graph=source_graph,
        exec_edges=np.ascontiguousarray(edges, dtype=np.int64),
        audit=audit,
    )


def verify_graph_binding(binding: Mapping[str, Any], *, grain: str, branch: str, graph_seed: Optional[int]) -> None:
    if binding.get("branch") != branch or binding.get("graph_seed") != graph_seed:
        raise GraphAuditError(
            f"graph binding identity mismatch: expected branch={branch}/graph_seed={graph_seed}, "
            f"got {binding.get('branch')}/{binding.get('graph_seed')}"
        )
    if binding.get("node_count") is None:
        raise GraphAuditError("graph binding is missing node_count")
    if str(binding.get("graph_seed")) != str(graph_seed) and graph_seed is None and binding.get("graph_seed") is not None:
        raise GraphAuditError("graph seed differs from trajectory identity")
    if grain != binding.get("grain", grain):
        raise GraphAuditError("graph grain differs from trajectory identity")
