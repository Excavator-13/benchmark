"""Synthetic fixture builders for T012 ablation tests and software evidence."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from benchmark.evolvegcn_h_comparison.tests.fixtures import build_synthetic_signal
from benchmark.multivariate_time_series.tests import t007_fixtures as t007f


def _cycle_edges(keys: Sequence[Tuple[int, int]], skills_per_ctx: int) -> List[Tuple[int, int, int]]:
    """Symmetric context-local cycles over the first skills_per_ctx-2 nodes.
    Returns ``(ctx, row_id, col_id)`` tuples using skill ids."""
    by_ctx: Dict[int, List[int]] = {}
    for ctx, skill in keys:
        by_ctx.setdefault(int(ctx), []).append(int(skill))
    rows: List[Tuple[int, int, int]] = []
    for ctx in sorted(by_ctx):
        skills = by_ctx[ctx][: max(3, skills_per_ctx - 2)]
        n = len(skills)
        for i in range(n):
            for offset in (1, 2):
                j = (i + offset) % n
                if i != j:
                    rows.append((ctx, skills[i], skills[j]))
                    rows.append((ctx, skills[j], skills[i]))
    return sorted(set(rows))


def build_ablation_fixture(
    root: Path,
    *,
    grain: str = "r0",
    contexts: Sequence[int] = (0,),
    skills_per_ctx: int = 8,
    edges_contexts: Optional[Sequence[int]] = None,
    signal_kind: str = "smooth",
    noise_seed: int = 7,
    reorder_rows: bool = False,
) -> Dict[str, Any]:
    """Write demand/graph/coverage files accepted by the T007 published-graph loader."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    keys = [(int(ctx), skill) for ctx in contexts for skill in range(skills_per_ctx)]
    if signal_kind == "smooth":
        _, smooth = build_synthetic_signal(
            num_contexts=len(contexts), skills_per_ctx=skills_per_ctx
        )
        signal = np.asarray(smooth, dtype=np.float64)
    elif signal_kind == "noise":
        signal = t007f.synthetic_signal(len(keys), seed=noise_seed)
    elif signal_kind == "constant":
        t = np.arange(36, dtype=np.float64)
        signal = np.stack(
            [np.full(36, 8.0 + i) + 0.05 * np.sin(0.5 * t + i * 0.3) for i in range(len(keys))]
        )
    elif signal_kind == "sine":
        t = np.arange(36, dtype=np.float64)
        signal = np.stack(
            [10.0 + 5.0 * np.sin(2.0 * np.pi * t / 12.0) for _ in range(len(keys))]
        )
    else:
        raise ValueError(signal_kind)
    rows = _cycle_edges(keys, skills_per_ctx)
    allowed = set(int(v) for v in (edges_contexts if edges_contexts is not None else contexts))
    rows = [row for row in rows if row[0] in allowed]
    # Include an isolated node and (when multiple contexts) an empty context.
    demand_path = root / "demand.parquet"
    graph_path = root / "graph.parquet"
    coverage_path = root / "coverage.npz"
    if reorder_rows:
        rng = np.random.default_rng(12345)
        order = rng.permutation(len(keys))
        keys_write = [keys[i] for i in order]
        signal_write = signal[order]
    else:
        keys_write, signal_write = keys, signal
    t007f.write_demand(demand_path, grain, keys_write, signal_write)
    graph_rows = list(reversed(rows)) if reorder_rows else rows
    t007f.write_graph(graph_path, grain, graph_rows)
    import hashlib

    graph_sha = hashlib.sha256(graph_path.read_bytes()).hexdigest()
    canonical = t007f.canonical_edges(keys, rows, grain)
    t007f.write_coverage(
        coverage_path,
        grain,
        keys,
        canonical,
        graph_sha256=graph_sha,
        graph_rows=len(rows),
    )
    return {
        "root": root,
        "grain": grain,
        "keys": keys,
        "signal": signal,
        "rows": rows,
        "edges": canonical,
        "demand": demand_path,
        "graph": graph_path,
        "coverage": coverage_path,
    }


def make_config_payload(
    fixture: Mapping[str, Any],
    *,
    output_root: Path,
    grain: Optional[str] = None,
    purpose: str = "fixture",
    epochs: int = 6,
    sample_epochs: int = 5,
    device: str = "cpu",
    limits: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    from .. import protocol as ab_protocol

    payload: Dict[str, Any] = {
        "schema_version": 1,
        "scientific_version": ab_protocol.SCIENTIFIC_VERSION,
        "grain": str(grain or fixture["grain"]),
        "purpose": purpose,
        "device": device,
        "output_root": str(output_root),
        "demand_path": str(fixture["demand"]),
        "graph_path": str(fixture["graph"]),
        "coverage_path": str(fixture["coverage"]),
        "epochs": int(epochs),
        "sample_epochs": int(sample_epochs),
    }
    if limits is None:
        limits = {
            "time_seconds": 100000,
            "ram_bytes": 1 << 30,
            "disk_bytes": 1 << 30,
            "spend_seconds": 100000,
        }
    payload["limits"] = limits
    return payload


def write_config(path: Path, payload: Mapping[str, Any]) -> Path:
    import json

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path
